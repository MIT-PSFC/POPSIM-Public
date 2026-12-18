import importlib
import importlib.util
import inspect
import os
import warnings
from collections.abc import Callable
from pathlib import Path

import loguru
from absl import logging as absl_logging

# Suppress noisy Orbax checkpoint warnings about temporary path identification
# These warnings occur during checkpoint cleanup but are benign
absl_logging.set_verbosity(absl_logging.ERROR)
warnings.filterwarnings("ignore", message=".*could not be identified as a temporary checkpoint path.*")

from popsim.ml import DataLoader, Trainer
from popsim.ml.grad_clipping import clip_by_running_norm
from popsim.ml.loggers import LoggerBase, NullLogger, WandbLogger
from popsim.ml.train_config import TrainConfig, load_dict, restore_config_types
from popsim.ml.train_run_builder import TrainRunBuilder


def launch_train(
    config: str | os.PathLike[str] | dict | TrainConfig, use_wandb: bool = False, logger: LoggerBase | None = None
) -> tuple[Trainer, DataLoader, DataLoader, DataLoader, dict]:
    """Launch a training run from a configuration dictionary.

    Args:
        config (str | os.PathLike[str] | dict): Path to a yaml file or a python module path pointing to a config dict (e.g. `popsim.modules fun_module.TRAIN_CONFIG)
        use_wandb (bool, optional): Whether to use Weights & Biases for logging. Defaults to False.
        logger (LoggerBase | None, optional): Logger of a run that does not use Weights & Biases. Defaults to None (nothing is logged).

    Returns:
        tuple[Trainer, DataLoader, DataLoader, DataLoader, dict]: Objects relevant to the training run.
    """
    if isinstance(config, TrainConfig):
        training_config = config
    else:
        training_config = TrainConfig.load(config)

    return _run_train(training_config, use_wandb=use_wandb, logger=logger)


def launch_sweep(
    config: str | os.PathLike[str] | dict | TrainConfig,
    sweep_config_path: str | os.PathLike[str] | dict,
    kwargs_sweep: dict | None = None,
    kwargs_agent: dict | None = None,
):
    """Launch a hyperparameter sweep using Weights & Biases.

    Args:
        config (str | os.PathLike[str] | dict | TrainConfig): "Path to a yaml file, toml file, or a python module path pointing to a config dict (e.g. `popsim.modules.fun_module.TRAIN_CONFIG)"
        sweep_config_path (str | os.PathLike[str] | dict): "Path to a yaml file, toml file, or a python module path pointing to a sweep config dict (e.g. `popsim.modules.fun_module.SWEEP_CONFIG)"
        kwargs_sweep (dict | None, optional): Additional keyword arguments to pass to `wandb.sweep`. Defaults to None.
        kwargs_agent (dict | None, optional): Additional keyword arguments to pass to `wandb.agent`. Defaults to None.
    """
    import wandb

    if isinstance(config, TrainConfig):
        training_config = config
    else:
        training_config = TrainConfig.load(config)
    sweep_config = load_dict(sweep_config_path)

    sweep_id = wandb.sweep(sweep_config, project=training_config.project, **(kwargs_sweep or {}))
    launch_agent(training_config, sweep_id, kwargs_agent)


def launch_agent(config: str | os.PathLike[str] | dict | TrainConfig, sweep_id: str, kwargs_agent: dict | None = None):
    """Launch a Weights & Biases agent as a part of a hyperparameter sweep.

    Args:
        config (str | os.PathLike[str] | dict | TrainConfig): "Path to a yaml file, toml file, or a python module path pointing to a config dict (e.g. `popsim.modules.fun_module.TRAIN_CONFIG)"
        sweep_id (str): The ID of the sweep to join.
        kwargs_agent (dict | None, optional): Additional keyword arguments to pass to `wandb.agent`. Defaults to None.

    """
    import wandb

    from popsim.ml.sweep_agent import CooperativeStopAgent

    if isinstance(config, TrainConfig):
        training_config = config
    else:
        training_config = TrainConfig.load(config)

    def _train_fn():
        trainer, *_ = _run_train(training_config, use_wandb=True, run_should_stop=agent.run_should_stop)
        run = wandb.run
        finish_sweep_run(run, trainer, stop_requested=agent.run_should_stop(run.id))

    # wandb.agent hardwires pyagent.Agent, whose stop kills the run thread with an injected exception.
    wandb.login()
    agent = CooperativeStopAgent(sweep_id, function=_train_fn, project=training_config.project, **(kwargs_agent or {}))
    agent.run()


def finish_sweep_run(run, trainer: Trainer, stop_requested: bool):
    """End a sweep trial as preempted when the wall-clock budget cut it short, else leave it to finish normally.

    The sweep holds a preempted run out of its bayes fit and requeues it,
    and the next agent resumes it from its checkpoint under the same run id.
    So every trial is scored on its full epoch budget, whatever device and job length it ran on.
    A trial the sweep stopped ends normally even when the budget ran out in the same epoch.
    """
    if not trainer.wall_budget_exceeded or stop_requested:
        return
    loguru.logger.info(f"Trial {run.id} stopped at the wall-clock budget, marking it preempted so the sweep requeues it")
    run.mark_preempting()
    run.finish(exit_code=1)


def resolve_transition_frac(optimizer_config: dict, steps_per_epoch: int, max_epochs: int) -> dict:
    """Convert a horizon-invariant transition_frac into absolute transition_steps.

    transition_frac is the learning-rate decay time constant as a fraction of steps_per_epoch * max_epochs.
    Sweeping the fraction lets tuned schedules transfer between epoch budgets, dataset sizes and batch sizes.
    Returns a copy with transition_frac replaced by transition_steps, or optimizer_config unchanged without it.
    """
    if "transition_frac" not in optimizer_config:
        return optimizer_config
    optimizer_config = dict(optimizer_config)
    frac = optimizer_config.pop("transition_frac")
    total_steps = steps_per_epoch * max_epochs
    transition_steps = max(1, round(frac * total_steps))
    loguru.logger.info(
        f"Resolved transition_frac={frac} to transition_steps={transition_steps} ({steps_per_epoch} steps/epoch x {max_epochs} epochs)"
    )
    optimizer_config["transition_steps"] = transition_steps
    return optimizer_config


def get_train_run_builder_class(train_run_builder: str | os.PathLike[str] | type) -> TrainRunBuilder:
    """Get the training run builder class from a string, path, or class."""
    if inspect.isclass(train_run_builder):
        if not issubclass(train_run_builder, TrainRunBuilder):
            raise TypeError(f"Expect {train_run_builder} to be a subclass of TrainRunBuilder.")
        return train_run_builder
    module_path, class_name = train_run_builder.rsplit(".", 1)
    if not importlib.util.find_spec(module_path):
        raise ImportError(f"Module {module_path} not found. Please check the config path.")
    module = importlib.import_module(module_path)
    train_run_builder_cls = getattr(module, class_name)
    if not issubclass(train_run_builder_cls, TrainRunBuilder):
        raise TypeError(f"{train_run_builder_cls} is not a subclass of TrainRunBuilder.")
    return train_run_builder_cls


def get_data_train_run_builder_class(train_run_builder: str | os.PathLike[str] | type, dataloader_config: dict) -> TrainRunBuilder:
    """The training run builder whose get_dataloaders builds a run's data.

    A submodule run names its main module's builder in dataloader_config["data_train_run_builder"],
    every other run builds its data with its own builder.
    This allows enforcing dataset consistency between the main module and its submodules.
    """
    data_train_run_builder = dataloader_config.get("data_train_run_builder") or train_run_builder
    return get_train_run_builder_class(data_train_run_builder)


def build_train_run(training_config: TrainConfig) -> tuple[Trainer, DataLoader, DataLoader, DataLoader]:
    """The trainer of a training run and its train, val and test dataloaders, built without training.

    _run_train trains on them, and a caller restoring a trained run restores the trainer's checkpoint instead.
    """
    loguru.logger.info(f"Building training run for {training_config.project}")
    # Built first, so settings it refuses raise before the data is loaded
    grad_clip = None
    if training_config.grad_clip_ratio is not None:
        grad_clip = clip_by_running_norm(
            window_steps=training_config.grad_clip_window_steps,
            max_ratio=training_config.grad_clip_ratio,
            min_norms=training_config.grad_clip_min_norms,
        )
    train_run_builder = get_train_run_builder_class(training_config.train_run_builder)
    data_train_run_builder = get_data_train_run_builder_class(training_config.train_run_builder, training_config.dataloader_config)
    loguru.logger.info("Loading the dataset and creating dataloaders...")
    _, train_dl, val_dl, test_dl = data_train_run_builder.get_dataloaders(training_config.dataloader_config)
    loguru.logger.info("Dataset and dataloaders created.")
    loguru.logger.info("Initializing the module...")
    model = train_run_builder.model_init(train_dl, training_config.model_init_config)
    loguru.logger.info("Initializing the loss function...")
    loss_fn = train_run_builder.get_loss_fn(training_config.loss_config)
    loguru.logger.info("Initializing the optimizer...")
    optimizer_config = resolve_transition_frac(training_config.optimizer_config, len(train_dl), training_config.max_epochs)
    optimizer = train_run_builder.get_optimizer(optimizer_config)
    loguru.logger.info("Building the trainer...")
    trainable_getter = train_run_builder.get_trainable_getter(training_config.model_init_config)
    trainer = Trainer(
        model=model,
        loss_fn=loss_fn,
        optimizer=optimizer,
        checkpoint_dir=training_config.checkpoint_dir,
        trainable_getter=trainable_getter,
        grad_clip=grad_clip,
        resume=training_config.resume,
        checkpoint_max_to_keep=training_config.checkpoint_max_to_keep,
        ema_horizon_epochs=training_config.ema_horizon_epochs,
        checkpoint_format=training_config.checkpoint_format,
    )
    loguru.logger.info("Trainer built.")
    return trainer, train_dl, val_dl, test_dl


def _run_train(
    training_config: TrainConfig,
    use_wandb: bool = False,
    run_should_stop: Callable[[str], bool] | None = None,
    logger: LoggerBase | None = None,
) -> tuple[Trainer, DataLoader, DataLoader, DataLoader, dict]:
    if use_wandb:
        if logger is not None:
            raise ValueError("A run logged to Weights & Biases takes no other logger")
        import wandb

        # A requeued sweep trial comes back under its run id, resume="allow" continues that run
        run = wandb.init(project=training_config.project, config=training_config.model_dump(), resume="allow")
        # Under a given checkpoint_dir each run keeps its own subdirectory, so a resumed trial finds its checkpoints
        checkpoint_dir = Path(training_config.checkpoint_dir) / run.id if training_config.checkpoint_dir else run.dir
        run.config.update({"checkpoint_dir": str(checkpoint_dir)}, allow_val_change=True)
        logger = WandbLogger(run, run_should_stop)
        # The run config holds the swept values, and the types wandb drops are restored from the config as it was given
        config_given = training_config.model_dump()
        config_wandb = dict(run.config)
        config_restored = restore_config_types(config_given, config_wandb)
        training_config = TrainConfig(**config_restored)
    elif logger is None:
        logger = NullLogger()

    trainer, train_dl, val_dl, test_dl = build_train_run(training_config)
    train_run_builder = get_train_run_builder_class(training_config.train_run_builder)

    loguru.logger.info("Starting training...")
    test_results = trainer.train(
        train_dl,
        val_dl,
        max_epochs=training_config.max_epochs,
        epochs_per_val=training_config.epochs_per_val,
        patience=training_config.patience,
        min_relative_improvement=training_config.min_relative_improvement,
        max_wall_seconds=training_config.max_wall_seconds,
        logger=logger,
        eval_suite=train_run_builder.get_val_eval_suite(training_config.val_eval_suite_config),
        test_dl=test_dl,
        test_eval_suite=train_run_builder.get_test_eval_suite(training_config.test_eval_suite_config),
    )
    return trainer, train_dl, val_dl, test_dl, test_results


if __name__ == "__main__":
    import fire

    fire.Fire(
        {
            "launch_train": launch_train,
            "launch_sweep": launch_sweep,
            "launch_agent": launch_agent,
        }
    )

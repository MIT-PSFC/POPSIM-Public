import contextlib
import os

import chex
import equinox as eqx
import jax
import jax.nn as jnn
import jax.numpy as jnp
import numpy as np
import optax
import pytest
import xarray as xr

from popsim import TimeDepModule
from popsim.ml.checkpointing import CHECKPOINT_FORMATS, TrainState, restore_model
from popsim.ml.dataloading import DataLoader, make_time_dep_dataloader, make_time_indep_dataloader
from popsim.ml.envs import ModuleTrainingEnv
from popsim.ml.eval import make_val_loss_eval_fn, run_evals
from popsim.ml.grad_clipping import clip_by_running_norm
from popsim.ml.loggers import LoggerBase, NullLogger
from popsim.ml.loss import IntegralLoss
from popsim.ml.partition import make_partition_by_members
from popsim.ml.split_utils import split_dataset_by_fracs
from popsim.ml.trainer import (
    MAX_HIGH_SKIP_EPOCHS,
    EarlyStopping,
    Trainer,
    TrainingDivergedError,
    step_nonfinite_check,
    train_epoch,
)
from popsim.simulate import StepperType
from popsim.tests.fixtures import oscillator_dataset  # noqa: F401  (pytest fixture)


class NeuralODE(TimeDepModule):
    @chex.dataclass
    class Config:
        nn: eqx.Module

    @chex.dataclass
    class State:
        state: dict[str, float]

    @chex.dataclass
    class Inputs:
        pass

    @chex.dataclass
    class Output:
        state: dict[str, float]

    config: Config

    def __init__(self, config):
        self.config = config

    def __call__(self, state: State, inputs: Inputs) -> tuple[State, Output]:
        state_flat = jnp.asarray(jax.tree.leaves(state.state))
        state_dot_flat = self.config.nn(state_flat)
        state_dot = NeuralODE.State(state=dict(zip(state.state.keys(), state_dot_flat)))
        output = NeuralODE.Output(state=state.state)
        return state_dot, output

class NeuralODEEnv(ModuleTrainingEnv):
    module: NeuralODE
    @staticmethod
    def create_state(observations, inputs):
        return NeuralODE.State(state={"y0": observations["y0"], "y1": observations["y1"]})

    @staticmethod
    def create_inputs(inputs):
        return NeuralODE.Inputs()

    def get_trainable(self):
        return self.module.config.nn

@pytest.mark.parametrize("use_val", [True, False])
@pytest.mark.parametrize("train_seg_length", [None, 31]) # 31 is chosen as an unusual segment length to test the code.
@pytest.mark.parametrize("optimizer", [optax.adabelief(5e-3), optax.lbfgs()])
@pytest.mark.parametrize("batch_size", [None, 1, 8])
@pytest.mark.parametrize("stepper", [StepperType.DIFFRAX_EULER, StepperType.SIMPLE_EULER])
def test_train_neural_ode(oscillator_dataset, use_val, train_seg_length, optimizer, batch_size, stepper, tmpdir):
    ds = oscillator_dataset

    nn = eqx.nn.MLP(in_size=2, out_size=2, width_size=16, depth=2, activation=jnn.softplus, key=jax.random.PRNGKey(0))
    module = NeuralODE(config=NeuralODE.Config(nn=nn))
    env = NeuralODEEnv(module=module, stepper=stepper)

    def loss(predictions, targets):
        y0_loss = optax.losses.l2_loss(predictions.state["y0"], targets["y0"])
        y1_loss = optax.losses.l2_loss(predictions.state["y1"], targets["y1"])
        return y0_loss + y1_loss


    if use_val:
        ds, val_ds = split_dataset_by_fracs(ds, (0.8, 0.2), "simulation", 42)
        val_dl = make_time_dep_dataloader(
            val_ds,
            time_coord="time",
            episode_coord="simulation",
            state_init_vars=["y0", "y1"],
            input_vars=[],
            target_vars=["y0", "y1"],
            segment_length=None,
            batch_size=batch_size
        )
    else:
        val_dl = None

    dl = make_time_dep_dataloader(
        ds,
        time_coord="time",
        episode_coord="simulation",
        state_init_vars=["y0", "y1"],
        input_vars=[],
        target_vars=["y0", "y1"],
        segment_length=train_seg_length,
        batch_size=batch_size
    )
    trainer = Trainer(
        model=env,
        loss_fn=IntegralLoss(loss),
        optimizer=optimizer,
        checkpoint_dir=tmpdir,
    )

    loss_start = trainer.compute_loss(dl if not use_val else val_dl)
    # Without a validation dataloader the trainer warns that checkpoints won't be saved.
    warn_ctx = pytest.warns(UserWarning, match="No validation DataLoader") if not use_val else contextlib.nullcontext()
    try:
        with warn_ctx:
            trainer.train(
                train_dl=dl,
                val_dl=val_dl,
                # Only val once to help ensure that the last epoch is the best, and hence the checkpoint is saved.
                max_epochs=20,
                epochs_per_val=20,
            )
    except RuntimeError as e:
        # Encountered a NaN during training
        # This is to be expected at batch_size=1, where lbfgs blows up on single samples.
        if batch_size != 1:
            raise e

    loss_end = trainer.compute_loss(dl if not use_val else val_dl)

    if batch_size == 1:
        # The batch size 1 case can be highly unstable, so expect it to not train well.
        assert loss_end["mean"] != loss_start["mean"]
        return

    assert loss_end["mean"]/loss_start["mean"] < 0.6


    if use_val:
        # Checkpoints are only saved when using a validation set.
        # Validation runs once, on the final epoch, so the best and latest checkpoints are the same single step.
        assert len(os.listdir(tmpdir)) == 1


        # Create a new trainer and load the checkpoint.
        new_trainer = Trainer(
            model=env,
            loss_fn=IntegralLoss(loss),
            optimizer=optimizer,
            checkpoint_dir=tmpdir,
        )

        # Check that the train_state of the new_trainer is not the same as the old trainer.
        assert new_trainer.train_state.step == 0
        assert new_trainer.train_state.epoch == 0

        # Check that the models are not the same.
        equals_tree = jax.tree.map(lambda x, y: jnp.all(x == y), trainer.train_state.model, new_trainer.train_state.model)
        equals_tree_leaves = jax.tree.leaves(equals_tree)
        # Check that the leaves of the equals_tree are not all True.
        assert not all(equals_tree_leaves)

        # Now restore the best checkpoint with the new_trainer.
        new_trainer.restore_best_checkpoint()
        assert new_trainer.train_state.step > 0
        assert new_trainer.train_state.epoch > 0

        # Check that the restored new_trainer is the same as the old trainer at the end of training.
        chex.assert_trees_all_equal(trainer.train_state, new_trainer.train_state)


class CountingLogger(LoggerBase):
    def __init__(self):
        self.val_epochs = []

    def log(self, dictionary):
        if "val/epoch" in dictionary:
            self.val_epochs.append(dictionary["val/epoch"])


def test_early_stopping_patience(oscillator_dataset):
    """With a zero learning rate the validation loss never improves, so training should stop
    after the first validation establishes the best loss and `patience` further validations pass."""
    ds = oscillator_dataset

    nn = eqx.nn.MLP(in_size=2, out_size=2, width_size=16, depth=2, activation=jnn.softplus, key=jax.random.PRNGKey(0))
    module = NeuralODE(config=NeuralODE.Config(nn=nn))
    env = NeuralODEEnv(module=module, stepper=StepperType.SIMPLE_EULER)

    def loss(predictions, targets):
        y0_loss = optax.losses.l2_loss(predictions.state["y0"], targets["y0"])
        y1_loss = optax.losses.l2_loss(predictions.state["y1"], targets["y1"])
        return y0_loss + y1_loss

    ds, val_ds = split_dataset_by_fracs(ds, (0.8, 0.2), "simulation", 42)
    dl_kwargs = dict(
        time_coord="time",
        episode_coord="simulation",
        state_init_vars=["y0", "y1"],
        input_vars=[],
        target_vars=["y0", "y1"],
        segment_length=None,
        batch_size=None,
        # Keep sample order deterministic so the validation loss is bit-identical between epochs.
        shuffle=False,
    )
    dl = make_time_dep_dataloader(ds, **dl_kwargs)
    val_dl = make_time_dep_dataloader(val_ds, **dl_kwargs)

    trainer = Trainer(
        model=env,
        loss_fn=IntegralLoss(loss),
        optimizer=optax.sgd(learning_rate=0.0),
    )

    patience = 1
    counting_logger = CountingLogger()
    trainer.train(
        train_dl=dl,
        val_dl=val_dl,
        max_epochs=20,
        epochs_per_val=1,
        patience=patience,
        logger=counting_logger,
    )

    # One validation to set the best loss, then `patience` validations with no improvement.
    assert len(counting_logger.val_epochs) == 1 + patience
    assert trainer.train_state.epoch < 20


def test_early_stopping_ignores_improvements_below_tolerance():
    """Only a loss beating the best by more than the relative tolerance resets the count.

    The first finite loss sets the best at any tolerance, since inf - tol * inf is NaN.
    """
    early_stopping = EarlyStopping(patience=2, min_relative_improvement=0.1)
    assert not early_stopping.should_stop(1.0)
    assert (early_stopping.best_loss, early_stopping.counter) == (1.0, 0)
    # 5 percent better counts as no improvement
    assert not early_stopping.should_stop(0.95)
    assert (early_stopping.best_loss, early_stopping.counter) == (1.0, 1)
    # 15 percent better resets the count
    assert not early_stopping.should_stop(0.85)
    assert (early_stopping.best_loss, early_stopping.counter) == (0.85, 0)
    assert not early_stopping.should_stop(0.8)
    assert early_stopping.should_stop(0.79)


class _LinearModel(eqx.Module):
    w: jax.Array

    def __call__(self, inputs):
        return {"y": self.w * inputs["x"]}


class _AffineModel(eqx.Module):
    w: jax.Array
    b: jax.Array

    def __call__(self, inputs):
        return {"y": self.w * inputs["x"] + self.b}


class _SqrtInputModel(eqx.Module):
    w: jax.Array

    def __call__(self, inputs):
        # A negative input makes the forward pass of that sample alone NaN.
        return {"y": self.w * jnp.sqrt(inputs["x"])}


class _StopRequestingLogger(NullLogger):
    def stop_requested(self) -> bool:
        return True


def _squared_error(prediction, target):
    return jnp.square(prediction["y"] - target["y"])


def _xy_dataloader(
    x: np.ndarray, y: np.ndarray, batch_size: int | None, pad_last: bool = False, shuffle: bool = False, fill_last: bool = False
) -> DataLoader:
    """A time-independent dataloader over one episode with input x and target y, unshuffled unless asked."""
    ds = xr.Dataset(
        {"x": (("episode", "time"), x.reshape(1, -1)), "y": (("episode", "time"), y.reshape(1, -1))},
        coords={"episode": [0], "time": np.arange(x.size, dtype=float)},
    )
    return make_time_indep_dataloader(
        ds,
        time_coord="time",
        episode_coord="episode",
        input_vars=["x"],
        target_vars=["y"],
        batch_size=batch_size,
        shuffle=shuffle,
        pad_last=pad_last,
        fill_last=fill_last,
    )


@pytest.mark.parametrize("optimizer", [optax.sgd(0.05), optax.lbfgs()], ids=["sgd", "lbfgs"])
@pytest.mark.parametrize(
    "x_values, batch_size, pad_last, x_values_clean, n_steps_masked",
    [
        # The final batch [5, 6] is padded to [5, 6, 6, 6], which would overweight 6 without the mask.
        ([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], 4, True, [1.0, 2.0, 3.0, 4.0, 5.0, 6.0], 0),
        # The retry masks out the NaN sample -2.
        ([1.0, -2.0, 3.0, 4.0], None, False, [1.0, 3.0, 4.0], 1),
        # The final batch [5, 6, -7] is padded with a copy of the NaN sample, so the retry must replace it too.
        ([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, -7.0], 4, True, [1.0, 2.0, 3.0, 4.0, 5.0, 6.0], 1),
    ],
    ids=["padded", "nan_retry", "padded_nan_retry"],
)
def test_masked_train_epoch_matches_clean_batches(optimizer, x_values, batch_size, pad_last, x_values_clean, n_steps_masked):
    """Padded rows and NaN samples add no loss or gradient.

    An epoch with them masked gives the same train state as an epoch on the same batches without them.
    lbfgs also checks that its line search evaluates the masked loss.
    """
    partition_fn = make_partition_by_members(lambda m: m)

    def _trained_epoch(x_list: list[float], pad_final_batch: bool) -> tuple[TrainState, dict]:
        x = np.asarray(x_list)
        y = np.ones_like(x)
        dl = _xy_dataloader(x, y, batch_size, pad_last=pad_final_batch)
        model = _SqrtInputModel(w=jnp.array(0.5))
        train_state = TrainState.create_new(model, partition_fn, optimizer)
        return train_epoch(train_state, partition_fn, _squared_error, optimizer, dl)

    train_state, train_metrics = _trained_epoch(x_values, pad_last)
    train_state_clean, _ = _trained_epoch(x_values_clean, pad_final_batch=False)

    assert train_metrics["train/nan_steps_masked"] == n_steps_masked
    assert train_metrics["train/nan_steps_skipped"] == 0
    # Not bit-identical, because the masked sum can reduce in a different order than the clean one.
    chex.assert_trees_all_close(train_state, train_state_clean, rtol=1e-12)


def _squared_error_inf_at_negative_target(prediction, target):
    """Squared error, +inf for a sample with a negative target, whose gradient is 0 and so stays finite"""
    squared_error = jnp.square(prediction["y"] - target["y"])
    return jnp.where(target["y"] < 0, jnp.inf, squared_error)


def test_inf_loss_sample_with_finite_gradient_masked_out():
    """A sample with a +inf loss and a finite gradient leaves no NaN in the step,
    only the +inf mean loss indicates there was a problem.

    The step is retaken without it, and gives the same train state as the batch without that sample.
    """
    partition_fn = make_partition_by_members(lambda m: m)
    optimizer = optax.sgd(0.05)

    def _trained_epoch(x_list: list[float], y_list: list[float]) -> tuple[TrainState, dict]:
        x = np.asarray(x_list)
        y = np.asarray(y_list)
        dl = _xy_dataloader(x, y, batch_size=None)
        model = _LinearModel(w=jnp.array(0.5))
        train_state = TrainState.create_new(model, partition_fn, optimizer)
        return train_epoch(train_state, partition_fn, _squared_error_inf_at_negative_target, optimizer, dl)

    train_state, train_metrics = _trained_epoch([1.0, 2.0, 3.0, 4.0], [1.0, -1.0, 2.0, 3.0])
    train_state_clean, train_metrics_clean = _trained_epoch([1.0, 3.0, 4.0], [1.0, 2.0, 3.0])

    assert train_metrics["train/nan_steps_masked"] == 1
    assert train_metrics["train/nan_steps_skipped"] == 0
    assert np.isfinite(train_metrics["train/loss"])
    np.testing.assert_allclose(train_metrics["train/loss"], train_metrics_clean["train/loss"], rtol=1e-12)
    chex.assert_trees_all_close(train_state, train_state_clean, rtol=1e-12)


@pytest.mark.parametrize(
    ("w", "b", "opt_value", "loss_value", "step_unusable"),
    [
        (0.5, 1.0, 0.0, 1.0, False),
        (np.inf, 1.0, 0.0, 1.0, True),
        (0.5, np.inf, 0.0, 1.0, False),
        (0.5, np.nan, 0.0, 1.0, True),
        (0.5, 1.0, np.inf, 1.0, False),
        (0.5, 1.0, np.nan, 1.0, True),
        (0.5, 1.0, 0.0, np.inf, True),
    ],
    ids=["finite", "trainable_inf", "frozen_inf", "frozen_nan", "opt_state_inf", "opt_state_nan", "loss_inf"],
)
def test_step_nonfinite_check_passes_infinity_only_in_frozen_leaves_and_opt_state(w, b, opt_value, loss_value, step_unusable):
    """An infinity fails the step in the loss or a trainable leaf, and passes in a frozen leaf or the optimizer state"""
    partition_fn = make_partition_by_members(lambda m: m.w)
    model = _AffineModel(w=jnp.array(w), b=jnp.array(b))
    opt_state = {"value": jnp.array(opt_value)}
    loss = jnp.array(loss_value)
    assert bool(step_nonfinite_check(model, partition_fn, opt_state, loss)) == step_unusable


def test_diverged_training_falls_back_to_best_checkpoint(tmpdir):
    """Skipping most steps for MAX_HIGH_SKIP_EPOCHS consecutive epochs aborts training.

    With batch_size=1 a NaN sample cannot be masked out, so 3 of the 4 steps are skipped every epoch.
    Without a checkpoint the TrainingDivergedError propagates.
    With one, the test eval runs on the best validated checkpoint from before the divergence.
    """
    x_train = np.array([1.0, -2.0, -3.0, -4.0])
    y_train = np.ones_like(x_train)
    train_dl = _xy_dataloader(x_train, y_train, batch_size=1)
    x_val = np.array([1.0, 2.0])
    y_val = np.ones_like(x_val)
    val_dl = _xy_dataloader(x_val, y_val, batch_size=None)
    test_eval_suite = {"loss": make_val_loss_eval_fn(_squared_error)}
    train_kwargs = dict(
        train_dl=train_dl, val_dl=val_dl, test_dl=val_dl, test_eval_suite=test_eval_suite, max_epochs=10, logger=NullLogger()
    )

    def _make_trainer(checkpoint_dir):
        model = _SqrtInputModel(w=jnp.array(0.5))
        return Trainer(model=model, loss_fn=_squared_error, optimizer=optax.sgd(0.05), checkpoint_dir=checkpoint_dir)

    trainer_without_checkpoint = _make_trainer(checkpoint_dir=None)
    with pytest.raises(TrainingDivergedError):
        trainer_without_checkpoint.train(**train_kwargs)
    assert trainer_without_checkpoint.train_state.epoch == MAX_HIGH_SKIP_EPOCHS

    trainer = _make_trainer(checkpoint_dir=tmpdir)
    test_results = trainer.train(**train_kwargs)
    assert "test/loss" in test_results
    # The val loss improves every epoch, so the best checkpoint is the last one validated before the abort.
    assert trainer.checkpoint_manager.all_steps() == [MAX_HIGH_SKIP_EPOCHS - 1]
    assert trainer.train_state.epoch == MAX_HIGH_SKIP_EPOCHS - 1


@pytest.mark.parametrize("checkpoint_format", CHECKPOINT_FORMATS)
def test_nan_validation_loss_keeps_best_checkpoint(tmpdir, checkpoint_format):
    """A NaN validation loss leaves the best checkpoint saved before it in place, and the test eval runs on that one"""
    x = np.linspace(0.1, 1.0, 8)
    dl = _xy_dataloader(x, 2.0 * x, batch_size=4)
    val_losses = iter([1.0, 0.5, float("nan"), 0.9])
    eval_suite = {"loss": lambda eval_data: {"mean": next(val_losses)}}
    test_eval_suite = {"loss": make_val_loss_eval_fn(_squared_error)}
    model = _LinearModel(w=jnp.array(0.0))
    trainer = Trainer(
        model=model, loss_fn=_squared_error, optimizer=optax.adam(0.05), checkpoint_dir=tmpdir, checkpoint_format=checkpoint_format
    )

    test_results = trainer.train(
        train_dl=dl, val_dl=dl, test_dl=dl, eval_suite=eval_suite, test_eval_suite=test_eval_suite, max_epochs=4, logger=NullLogger()
    )
    assert "test/loss" in test_results
    # Epoch 3 is validated at NaN, so epoch 2 stays the best and epoch 4 is only the latest
    assert trainer.checkpoint_manager.best_step() == 2
    assert trainer.checkpoint_manager.all_steps() == [2, 4]
    assert trainer.train_state.epoch == 2


def test_stop_request_ends_training_without_test_eval(tmpdir):
    """A logger stop request ends training at the first epoch boundary and skips the test eval."""
    x = np.linspace(0.1, 1.0, 8)
    dl = _xy_dataloader(x, 2.0 * x, batch_size=4)
    test_eval_suite = {"loss": make_val_loss_eval_fn(_squared_error)}
    model = _LinearModel(w=jnp.array(0.0))
    trainer = Trainer(model=model, loss_fn=_squared_error, optimizer=optax.adam(0.05), checkpoint_dir=tmpdir)

    test_results = trainer.train(
        train_dl=dl, val_dl=dl, test_dl=dl, test_eval_suite=test_eval_suite, max_epochs=5, logger=_StopRequestingLogger()
    )
    assert test_results is None
    assert trainer.train_state.epoch == 1


class _PassStartRecordingDataLoader(DataLoader):
    """A dataloader which keeps the pass number and the model weight every call to set_epoch gives it."""

    def __init__(self, dl: DataLoader):
        super().__init__(dl.dataset, batch_size=dl.batch_size, shuffle=dl.shuffle)
        self.pass_starts: list[tuple[int, float]] = []

    def set_epoch(self, epoch: int, model=None):
        super().set_epoch(epoch, model)
        weight = float(model.w)
        self.pass_starts.append((epoch, weight))


def test_train_dataloader_gets_live_model_at_every_pass_start(tmpdir):
    """Every pass hands the train dataloader its number and the model as the passes before trained it."""
    x = np.linspace(0.1, 1.0, 8)
    xy_dl = _xy_dataloader(x, 2.0 * x, batch_size=4)
    train_dl = _PassStartRecordingDataLoader(xy_dl)
    model = _LinearModel(w=jnp.array(0.0))
    trainer = Trainer(model=model, loss_fn=_squared_error, optimizer=optax.sgd(0.05), checkpoint_dir=tmpdir)

    trainer.train(train_dl=train_dl, val_dl=xy_dl, max_epochs=3, logger=NullLogger())

    pass_numbers = [pass_number for pass_number, _ in train_dl.pass_starts]
    pass_weights = [weight for _, weight in train_dl.pass_starts]
    assert pass_numbers == [0, 1, 2]
    # The first pass starts from the initial weight, each later one from a weight closer to the target 2
    assert pass_weights[0] == 0.0
    assert pass_weights[0] < pass_weights[1] < pass_weights[2] < 2.0
    # The last pass trained past the weight it started with
    assert float(trainer.train_state.model.w) > pass_weights[2]


def test_step_output_recorder_gets_outputs_of_model_each_step_started_from():
    """A loader with a step_output_recorder gets every batch with the outputs of the model its step started from.

    The model is y = w x, so the outputs over the inputs of a batch are the weight the step started from:
    the initial weight for the first batch, and the weight one SGD step on the first batch gives for the second.
    """
    x = np.linspace(0.1, 1.0, 8)
    dl = _xy_dataloader(x, 2.0 * x, batch_size=4)
    recorded_weights = []

    def record_weights(batch, outputs):
        batch_x = np.asarray(batch.ds["x"].data)
        batch_y = np.asarray(outputs["y"])
        batch_weights = batch_y.reshape(-1) / batch_x.reshape(-1)
        recorded_weights.append(batch_weights)

    dl.step_output_recorder = record_weights
    learning_rate = 0.5
    optimizer = optax.sgd(learning_rate)
    partition_fn = make_partition_by_members(lambda m: m)
    train_state = TrainState.create_new(_LinearModel(w=jnp.array(0.0)), partition_fn, optimizer)

    train_epoch(train_state, partition_fn, _squared_error, optimizer, dl)

    weight_first = 0.0
    x_first = x[:4]
    # d/dw of (w x - 2 x)^2 for each sample of the first batch, the loss is their mean
    sample_gradients_first = 2.0 * (weight_first - 2.0) * x_first**2
    gradient_first = np.mean(sample_gradients_first)
    weight_second = weight_first - learning_rate * gradient_first
    assert len(recorded_weights) == 2
    np.testing.assert_allclose(recorded_weights[0], weight_first, atol=1e-12)
    np.testing.assert_allclose(recorded_weights[1], weight_second, rtol=1e-6)


def test_averaged_trainable_running_mean_then_ema():
    """The weight average is the exact running mean of the init and every iterate up to the horizon, then an EMA over it.

    A one-sample loader makes each train_epoch call one step.
    """
    x = np.array([0.5])
    dl = _xy_dataloader(x, 2.0 * x, batch_size=1)
    optimizer = optax.sgd(0.5)
    partition_fn = make_partition_by_members(lambda m: m)
    average_horizon_steps = 3
    train_state = TrainState.create_new(_LinearModel(w=jnp.array(0.0)), partition_fn, optimizer, average_weights=True)

    iterates = [float(train_state.model.w)]
    average_expected = iterates[0]
    for _ in range(6):
        train_state, _ = train_epoch(train_state, partition_fn, _squared_error, optimizer, dl, average_horizon_steps=average_horizon_steps)
        iterates.append(float(train_state.model.w))
        if train_state.step + 1 <= average_horizon_steps:
            average_expected = np.mean(iterates)
        else:
            average_expected = average_expected + (iterates[-1] - average_expected) / average_horizon_steps
        np.testing.assert_allclose(float(train_state.averaged_trainable.w), average_expected, rtol=1e-12)
    # The iterate kept moving, so the average lags it
    assert float(train_state.averaged_trainable.w) != iterates[-1]


def test_validation_and_checkpoint_use_averaged_model(tmpdir):
    """Validation, the best checkpoint and the test eval are the averaged model's, never the live iterate's.

    The frozen leaf has no slot in the average and is the live model's in the evaluated model.
    """
    x = np.linspace(0.1, 1.0, 8)
    dl = _xy_dataloader(x, 2.0 * x + 0.5, batch_size=2)
    loss_eval_suite = {"loss": make_val_loss_eval_fn(_squared_error)}
    model = _AffineModel(w=jnp.array(0.0), b=jnp.array(0.5))
    trainer = Trainer(
        model=model,
        loss_fn=_squared_error,
        optimizer=optax.sgd(0.1),
        checkpoint_dir=tmpdir,
        trainable_getter=lambda m: m.w,
        ema_horizon_epochs=2.0,
    )
    trainer.train(train_dl=dl, val_dl=dl, test_dl=dl, test_eval_suite=loss_eval_suite, max_epochs=6, patience=100, logger=NullLogger())

    # train() restored the best checkpoint for the test eval
    assert trainer.train_state.averaged_trainable.b is None
    assert float(trainer.eval_model.b) == float(trainer.train_state.model.b) == 0.5
    assert float(trainer.eval_model.w) != float(trainer.train_state.model.w)
    model_restored = restore_model(trainer.checkpoint_manager, model)
    chex.assert_trees_all_equal(model_restored, trainer.eval_model)

    best_val_loss = trainer.early_stopping.best_loss
    averaged_loss = trainer.compute_loss(dl)
    assert float(averaged_loss["mean"]) == best_val_loss
    raw_eval_results = run_evals(trainer.train_state.model, dl, loss_eval_suite)
    assert float(raw_eval_results["loss"]["mean"]) != best_val_loss


@pytest.mark.parametrize("checkpoint_format", CHECKPOINT_FORMATS)
@pytest.mark.parametrize("ema_horizon_epochs", [None, 2.5], ids=["raw", "averaged"])
def test_resume_across_wall_budget_matches_uninterrupted(tmpdir, ema_horizon_epochs, checkpoint_format):
    """Stopping on the wall budget and resuming twice gives exactly the uninterrupted result.

    Session 1 stops after epoch 1, which has no validation, so it saves a checkpoint without a loss.
    Session 2 resumes there, validates epoch 2 and stops again.
    Session 3 finishes and runs the test eval on the best checkpoint.
    Every session builds fresh dataloaders like a resumed job,
    and the shuffled, filled training passes still replay the uninterrupted run's batches.
    """
    x = np.linspace(0.1, 1.0, 10)
    test_eval_suite = {"loss": make_val_loss_eval_fn(_squared_error)}

    def _train_kwargs() -> dict:
        train_dl = _xy_dataloader(x, 2.0 * x, batch_size=4, shuffle=True, fill_last=True)
        eval_dl = _xy_dataloader(x, 2.0 * x, batch_size=4)
        return dict(
            train_dl=train_dl,
            val_dl=eval_dl,
            test_dl=eval_dl,
            test_eval_suite=test_eval_suite,
            max_epochs=5,
            epochs_per_val=2,
            logger=NullLogger(),
        )

    # Momentum makes the result depend on the batch order, which Adam on this model normalizes away
    def _make_trainer(checkpoint_dir, resume=False):
        model = _LinearModel(w=jnp.array(0.0))
        optimizer = optax.sgd(0.05, momentum=0.9)
        return Trainer(
            model=model,
            loss_fn=_squared_error,
            optimizer=optimizer,
            checkpoint_dir=checkpoint_dir,
            resume=resume,
            ema_horizon_epochs=ema_horizon_epochs,
            checkpoint_format=checkpoint_format,
        )

    reference = _make_trainer(tmpdir / "reference")
    reference_test_results = reference.train(**_train_kwargs())

    checkpoint_dir = tmpdir / "resumed"
    session_1 = _make_trainer(checkpoint_dir)
    assert session_1.train(**_train_kwargs(), max_wall_seconds=0.0) is None
    assert session_1.checkpoint_manager.all_steps() == [1]
    assert session_1.checkpoint_manager.best_step() is None

    session_2 = _make_trainer(checkpoint_dir, resume=True)
    assert session_2.train_state.epoch == 1
    assert session_2.train(**_train_kwargs(), max_wall_seconds=0.0) is None
    assert session_2.checkpoint_manager.all_steps() == [2]
    assert session_2.checkpoint_manager.best_step() == 2

    session_3 = _make_trainer(checkpoint_dir, resume=True)
    assert session_3.train_state.epoch == 2
    resumed_test_results = session_3.train(**_train_kwargs())
    # Only the best and the latest checkpoint are kept: without averaging the validation of epoch 4 is the best
    steps_kept_expected = [4, 5] if ema_horizon_epochs is None else [5]
    assert session_3.checkpoint_manager.all_steps() == steps_kept_expected

    chex.assert_trees_all_equal(session_3.train_state, reference.train_state)
    chex.assert_trees_all_equal(resumed_test_results, reference_test_results)


# Samples of the gradient clipping tests
# every gradient of a model at w = 0 has norm 2 but that of the last sample, 1000 times larger
CLIP_TEST_EPOCH_STEPS = 6
CLIP_TEST_X = np.ones(CLIP_TEST_EPOCH_STEPS)
CLIP_TEST_Y = np.asarray([1.0, 1.0, 1.0, 1.0, 1.0, 1000.0])
# Small enough that w, and with it every gradient, stays within 1 percent over the test
CLIP_TEST_LEARNING_RATE = 1e-7


def test_train_epoch_reports_grad_norms_and_clipped_fraction():
    """An epoch reports the gradient norms before the clip and the fraction of its steps clip_by_running_norm clipped.

    The outlier of the first epoch comes before min_norms norms are recorded and passes.
    The one of the second epoch is clipped to 10 times the median norm, so w moves by the learning rate times 20 instead of 2000.
    Without clip_by_running_norm an epoch reports the norms and no clipped fraction.
    """
    partition_fn = make_partition_by_members(lambda m: m)
    dl = _xy_dataloader(CLIP_TEST_X, CLIP_TEST_Y, batch_size=1)
    model = _LinearModel(w=jnp.array(0.0))
    sgd = optax.sgd(CLIP_TEST_LEARNING_RATE)
    grad_clip = clip_by_running_norm(window_steps=50, max_ratio=10.0, min_norms=10)
    optimizer = optax.chain(grad_clip, sgd)
    train_state = TrainState.create_new(model, partition_fn, optimizer)

    train_state, metrics_epoch_1 = train_epoch(train_state, partition_fn, _squared_error, optimizer, dl)
    w_before_epoch_2 = float(train_state.model.w)
    train_state, metrics_epoch_2 = train_epoch(train_state, partition_fn, _squared_error, optimizer, dl)
    w_after_epoch_2 = float(train_state.model.w)
    w_step_epoch_2 = w_after_epoch_2 - w_before_epoch_2

    assert metrics_epoch_1["train/grad_clip_fraction"] == 0.0
    assert metrics_epoch_2["train/grad_clip_fraction"] == 1 / CLIP_TEST_EPOCH_STEPS
    for metrics in (metrics_epoch_1, metrics_epoch_2):
        np.testing.assert_allclose(metrics["train/grad_norm_median"], 2.0, rtol=0.01)
        np.testing.assert_allclose(metrics["train/grad_norm_max"], 2000.0, rtol=0.01)
    # Five steps along a gradient of norm 2 and the clipped one along 20
    w_step_expected = CLIP_TEST_LEARNING_RATE * (5 * 2.0 + 20.0)
    np.testing.assert_allclose(w_step_epoch_2, w_step_expected, rtol=0.01)

    train_state_plain = TrainState.create_new(model, partition_fn, sgd)
    _, metrics_plain = train_epoch(train_state_plain, partition_fn, _squared_error, sgd, dl)
    np.testing.assert_allclose(metrics_plain["train/grad_norm_max"], 2000.0, rtol=0.01)
    assert "train/grad_clip_fraction" not in metrics_plain


@pytest.mark.parametrize("checkpoint_format", CHECKPOINT_FORMATS)
def test_resumed_run_keeps_grad_clip_window(tmpdir, checkpoint_format):
    """A run resumed after its first epoch clips the outlier of its second epoch like an uninterrupted run.

    The clip needs the norms recorded before the resume: on the 5 norms the second epoch records before its outlier it would clip nothing.
    """
    test_eval_suite = {"loss": make_val_loss_eval_fn(_squared_error)}

    # Validation on the samples without the outlier, whose loss (w - 1)^2 falls by a resolvable 6e-6 of itself over the second epoch,
    # so the second epoch holds the best checkpoint, the one train() ends on
    x_val = CLIP_TEST_X[:-1]
    y_val = CLIP_TEST_Y[:-1]

    def _train_kwargs() -> dict:
        train_dl = _xy_dataloader(CLIP_TEST_X, CLIP_TEST_Y, batch_size=1)
        eval_dl = _xy_dataloader(x_val, y_val, batch_size=None)
        return dict(
            train_dl=train_dl,
            val_dl=eval_dl,
            test_dl=eval_dl,
            test_eval_suite=test_eval_suite,
            max_epochs=2,
            epochs_per_val=1,
            logger=NullLogger(),
        )

    def _make_trainer(checkpoint_dir, resume=False):
        model = _LinearModel(w=jnp.array(0.0))
        optimizer = optax.sgd(CLIP_TEST_LEARNING_RATE)
        grad_clip = clip_by_running_norm(window_steps=50, max_ratio=10.0, min_norms=10)
        return Trainer(
            model=model,
            loss_fn=_squared_error,
            optimizer=optimizer,
            checkpoint_dir=checkpoint_dir,
            grad_clip=grad_clip,
            resume=resume,
            checkpoint_format=checkpoint_format,
        )

    reference = _make_trainer(tmpdir / "reference")
    reference.train(**_train_kwargs())
    # The reference ends on the state after its last step, the outlier of the second epoch, which was clipped
    assert reference.train_state.step == 2 * CLIP_TEST_EPOCH_STEPS
    clip_scale_reference = optax.tree.get(reference.train_state.opt_state, "clip_scale")
    np.testing.assert_allclose(clip_scale_reference, 0.01, rtol=0.01)

    checkpoint_dir = tmpdir / "resumed"
    session_1 = _make_trainer(checkpoint_dir)
    assert session_1.train(**_train_kwargs(), max_wall_seconds=0.0) is None
    session_2 = _make_trainer(checkpoint_dir, resume=True)
    assert session_2.train_state.epoch == 1
    session_2.train(**_train_kwargs())

    chex.assert_trees_all_equal(session_2.train_state, reference.train_state)


def test_patience_count_survives_wall_budget_resumes(tmpdir):
    """A run cut by the wall budget after every epoch early-stops at the same epoch as an uninterrupted one.

    A zero learning rate keeps the validation loss constant,
    so the first validation sets the best loss and each later one adds to the count.
    Restarting the count on resume would never let a run cut after every epoch reach the patience.
    """
    x = np.linspace(0.1, 1.0, 8)
    dl = _xy_dataloader(x, 2.0 * x, batch_size=4)
    patience = 2
    train_kwargs = dict(train_dl=dl, val_dl=dl, max_epochs=20, epochs_per_val=1, patience=patience, logger=NullLogger())

    def _make_trainer(checkpoint_dir, resume=False):
        model = _LinearModel(w=jnp.array(0.5))
        return Trainer(model=model, loss_fn=_squared_error, optimizer=optax.sgd(0.0), checkpoint_dir=checkpoint_dir, resume=resume)

    reference = _make_trainer(tmpdir / "reference")
    reference.train(**train_kwargs)
    assert reference.train_state.epoch == 1 + patience

    checkpoint_dir = tmpdir / "resumed"
    session = _make_trainer(checkpoint_dir)
    session.train(**train_kwargs, max_wall_seconds=0.0)
    while session.wall_budget_exceeded:
        session = _make_trainer(checkpoint_dir, resume=True)
        session.train(**train_kwargs, max_wall_seconds=0.0)

    assert session.train_state.epoch == reference.train_state.epoch
    assert session.early_stopping.state() == reference.early_stopping.state()


def test_resumed_early_stopped_run_trains_no_further(tmpdir):
    """A run resumed after it stopped early, as when its job died before the test eval, trains no further.

    A zero learning rate keeps the validation loss constant, so the run stops after 1 + patience epochs.
    Another validation interval on resume could move the best checkpoint.
    """
    x = np.linspace(0.1, 1.0, 8)
    dl = _xy_dataloader(x, 2.0 * x, batch_size=4)
    patience = 2
    train_kwargs = dict(train_dl=dl, val_dl=dl, max_epochs=20, epochs_per_val=1, patience=patience, logger=NullLogger())

    def _make_trainer(resume=False):
        model = _LinearModel(w=jnp.array(0.5))
        return Trainer(model=model, loss_fn=_squared_error, optimizer=optax.sgd(0.0), checkpoint_dir=tmpdir, resume=resume)

    stopped_early = _make_trainer()
    stopped_early.train(**train_kwargs)
    assert stopped_early.train_state.epoch == 1 + patience
    checkpoint_steps = stopped_early.checkpoint_manager.all_steps()

    resumed = _make_trainer(resume=True)
    resumed.train(**train_kwargs)
    assert resumed.train_state.epoch == 1 + patience
    assert resumed.checkpoint_manager.all_steps() == checkpoint_steps

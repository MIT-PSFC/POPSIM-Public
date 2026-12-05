"""Toy TrainRunBuilder shared by the popsim.ml tests"""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax
import xarray as xr

from popsim.ml.dataloading import make_time_indep_dataloader
from popsim.ml.eval import make_val_loss_eval_fn
from popsim.ml.train_run_builder import TrainRunBuilder


class _LinearModel(eqx.Module):
    slope: jax.Array
    offset: jax.Array

    def __call__(self, inputs):
        y_pred = self.slope * inputs["x"] + self.offset
        return {"y": y_pred}


def _squared_error(prediction, target):
    residual = prediction["y"] - target["y"]
    return jnp.square(residual)


def _noisy_line_split(n_samples: int, rng: np.random.Generator) -> xr.Dataset:
    x = rng.uniform(-1.0, 1.0, size=(1, n_samples))
    noise = rng.normal(0.0, 0.1, size=(1, n_samples))
    y = 3.0 * x - 0.5 + noise
    time_coord = np.arange(n_samples, dtype=float)
    return xr.Dataset(
        {"x": (("episode", "time"), x), "y": (("episode", "time"), y)},
        coords={"episode": [0], "time": time_coord},
    )


class ToyTrainRunBuilder(TrainRunBuilder):
    """Least-squares line fit, a concrete builder for a TrainConfig to name

    Its test eval logs test/loss.mean, so a sweep trial stopped before testing is visibly missing it
    """

    @staticmethod
    def get_dataloaders(dataloader_config):
        rng = np.random.default_rng(dataloader_config["seed"])
        ds_train = _noisy_line_split(dataloader_config["n_train"], rng)
        ds_val = _noisy_line_split(dataloader_config["n_eval"], rng)
        ds_test = _noisy_line_split(dataloader_config["n_eval"], rng)
        dl_kwargs = dict(time_coord="time", episode_coord="episode", input_vars=["x"], target_vars=["y"])
        train_dl = make_time_indep_dataloader(
            ds_train, batch_size=dataloader_config["batch_size"], shuffle=True, drop_last=True, **dl_kwargs
        )
        val_dl = make_time_indep_dataloader(ds_val, shuffle=False, **dl_kwargs)
        test_dl = make_time_indep_dataloader(ds_test, shuffle=False, **dl_kwargs)
        return ds_train, train_dl, val_dl, test_dl

    @staticmethod
    def model_init(train_dl, model_init_config):
        return _LinearModel(slope=jnp.array(0.0), offset=jnp.array(0.0))

    @staticmethod
    def get_loss_fn(config):
        return _squared_error

    @staticmethod
    def get_optimizer(config):
        return optax.sgd(config["learning_rate"])

    @staticmethod
    def get_test_eval_suite(config):
        return {"loss": make_val_loss_eval_fn(_squared_error)}

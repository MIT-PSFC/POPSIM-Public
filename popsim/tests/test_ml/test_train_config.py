import math
import tempfile

import pytest
import yaml
from pydantic import ValidationError

from popsim.ml.train_config import TrainConfig, restore_config_types
from popsim.simulate import StepperType
from popsim.tests.test_ml.toy_train_run_builder import ToyTrainRunBuilder

VALID_INPUT_EXAMPLE = {
    "project": "test_project",
    "train_run_builder": "foo",
    "max_epochs": 10,
    "epochs_per_val": 2,
    "checkpoint_dir": None,
    "patience": None,
    "dataloader_config": {},
    "model_init_config": {},
    "loss_config": {},
    "optimizer_config": {},
    "trainable_getter_config": None,
    "val_eval_suite_config": None,
    "test_eval_suite_config": None,
}

INVALID_INPUT_EXAMPLE = {
    "foo": "bar",
}

def _provided_test_fields(config: TrainConfig) -> dict:
    """The dumped values of only the fields set in VALID_INPUT_EXAMPLE, ignoring defaults."""
    config_dump = config.model_dump()
    return {key: config_dump[key] for key in VALID_INPUT_EXAMPLE}

def test_valid_input():
    # From dictionary
    config = TrainConfig.load(VALID_INPUT_EXAMPLE)
    assert isinstance(config, TrainConfig)
    assert _provided_test_fields(config) == VALID_INPUT_EXAMPLE

    # From YAML file
    with tempfile.NamedTemporaryFile(mode="w", delete=False, suffix=".yaml", encoding="utf-8") as temp_file:
        yaml.dump(VALID_INPUT_EXAMPLE, temp_file)
        temp_file_path = temp_file.name

    config_from_yaml = TrainConfig.load(temp_file_path)
    assert isinstance(config_from_yaml, TrainConfig)
    assert _provided_test_fields(config_from_yaml) == VALID_INPUT_EXAMPLE

    # From module path
    config_from_module = TrainConfig.load(__name__ + ".VALID_INPUT_EXAMPLE")
    assert isinstance(config_from_module, TrainConfig)
    assert _provided_test_fields(config_from_module) == VALID_INPUT_EXAMPLE

def test_invalid_input():
    with pytest.raises(ValueError):
        TrainConfig.load(INVALID_INPUT_EXAMPLE)

    with tempfile.NamedTemporaryFile(mode="w", delete=False, suffix=".yaml", encoding="utf-8") as temp_file:
        yaml.dump(INVALID_INPUT_EXAMPLE, temp_file)
        temp_file_path = temp_file.name

    with pytest.raises(ValueError):
        TrainConfig.load(temp_file_path)

    with pytest.raises(ValueError):
        TrainConfig.load(__name__ + ".INVALID_INPUT_EXAMPLE")


def test_restore_config_types_recovers_config_logged_to_wandb():
    """A config read back from wandb builds the TrainConfig it was logged from, except where a sweep changed it"""
    config_given = TrainConfig(
        project="test_project",
        train_run_builder=ToyTrainRunBuilder,
        max_epochs=10,
        epochs_per_val=2,
        min_relative_improvement=1.0,
        dataloader_config={"device_weights": {0: 1.0, 1: 2.5}, "target_vars": ("n_e", "t_e"), "segments": [{"window": (8, 4)}]},
        model_init_config={"nn_width": 8, "widths": (16, 16), "stepper": StepperType.SIMPLE_EULER, "clip": float("nan")},
        loss_config={"huber_delta": 1.0, "floors": {"cmod": (0.1, 2.0)}, "nan_ok": True},
        optimizer_config={"lr0": 1e-3, "lrf_frac": 1.0},
    )
    # What wandb returns for it: string keys, lists, ints for whole floats, names of enum members, dotted paths of classes, None for NaN
    config_wandb = config_given.model_dump() | {
        "train_run_builder": "popsim.tests.test_ml.toy_train_run_builder.ToyTrainRunBuilder",
        "min_relative_improvement": 1,
        "dataloader_config": {"device_weights": {"0": 1, "1": 2.5}, "target_vars": ["n_e", "t_e"], "segments": [{"window": [8, 4]}]},
        "model_init_config": {"nn_width": 8, "widths": [16, 16], "stepper": "SIMPLE_EULER", "clip": None},
        "loss_config": {"huber_delta": 1, "floors": {"cmod": [0.1, 2]}, "nan_ok": True},
        "optimizer_config": {"lr0": 0.001, "lrf_frac": 1},
    }
    config_restored = restore_config_types(config_given.model_dump(), config_wandb)
    # NaN never equals itself, so the clip is compared apart from the rest
    clip_restored = config_restored["model_init_config"].pop("clip")
    assert math.isnan(clip_restored)
    config_dump_expected = config_given.model_dump()
    config_dump_expected["model_init_config"].pop("clip")
    assert config_restored == config_dump_expected
    assert config_restored["train_run_builder"] is ToyTrainRunBuilder
    assert config_restored["model_init_config"]["stepper"] is StepperType.SIMPLE_EULER
    device_weights = config_restored["dataloader_config"]["device_weights"]
    assert all(isinstance(key, int) for key in device_weights)
    assert all(isinstance(weight, float) for weight in device_weights.values())
    assert isinstance(config_restored["dataloader_config"]["target_vars"], tuple)
    assert isinstance(config_restored["dataloader_config"]["segments"][0]["window"], tuple)
    assert isinstance(config_restored["loss_config"]["huber_delta"], float)
    assert isinstance(config_restored["loss_config"]["floors"]["cmod"][1], float)

    # A sweep changes values, an enum member, the length of a tuple, the builder, replaces a None, and adds a key the given config lacks
    config_swept = config_wandb | {
        "train_run_builder": "some_module.OtherBuilder",
        "patience": 5,
        "model_init_config": {"nn_width": 32, "widths": [64, 64, 64], "stepper": "DISCRETE", "clip": 2, "nn_depth": 3},
        "optimizer_config": {"lr0": 2, "lrf_frac": 0.5},
    }
    config_restored = restore_config_types(config_given.model_dump(), config_swept)
    assert config_restored["train_run_builder"] == "some_module.OtherBuilder"
    assert config_restored["patience"] == 5
    model_init_expected = {"nn_width": 32, "widths": (64, 64, 64), "stepper": StepperType.DISCRETE, "clip": 2.0, "nn_depth": 3}
    assert config_restored["model_init_config"] == model_init_expected
    assert config_restored["optimizer_config"] == {"lr0": 2.0, "lrf_frac": 0.5}
    assert isinstance(config_restored["optimizer_config"]["lr0"], float)
    assert isinstance(config_restored["model_init_config"]["clip"], float)


def test_isolated_configs():
    config_a = TrainConfig.load(VALID_INPUT_EXAMPLE)

    with pytest.raises(ValidationError):
        config_a.project = "modified_project"

    config_b = config_a.model_copy()
    assert config_a == config_b

    config_a.dataloader_config.update({"new_key": "new_value"})
    assert config_b.dataloader_config.get("new_key") is None

    with pytest.raises(Warning):
        config_a.model_copy(deep=False)

    # An update is not validated by pydantic, a field TrainConfig does not have must still raise
    with pytest.raises(ValueError, match="grad_clip"):
        config_a.model_copy(update={"grad_clip": 1.0})

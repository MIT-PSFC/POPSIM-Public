import jax.numpy as jnp
import numpy as np
import pytest

import popsim.ml.envs as envs
from popsim.modules.module_examples import HybridExample
from popsim.simulate import StepperType


def test_eval_env_specification():
    class GoodEvalEnv(envs.ModuleEvalEnv):
        module: HybridExample

        def __init__(self, module: HybridExample):
            self.module = module

        def create_state(self, observations, inputs):
            pass

        def create_inputs(self, inputs):
            pass

    module = HybridExample()
    eval_env = GoodEvalEnv(module)
    assert eval_env is not None

    class EvalEnvWrongName(envs.ModuleEvalEnv):
        modules: HybridExample

        def __init__(self, module: HybridExample):
            self.modules = module

        def create_state(self, observations, inputs):
            pass

        def create_inputs(self, inputs):
            pass

    with pytest.raises(TypeError):
        eval_env = EvalEnvWrongName(module)

    class EvalEnvMissingMethod(envs.ModuleEvalEnv):
        module: HybridExample

        def __init__(self, module: HybridExample):
            self.module = module

        def create_state(self, observations, inputs):
            pass

    with pytest.raises(TypeError):
        eval_env = EvalEnvMissingMethod(module)


def test_train_env_specification():
    module = HybridExample()

    class GoodTrainEnv(envs.ModuleTrainingEnv):
        module: HybridExample

        def __init__(self, module: HybridExample):
            self.module = module

        def create_state(self, observations, inputs):
            pass

        def create_inputs(self, inputs):
            pass

        def get_trainable(self):
            pass

    train_env = GoodTrainEnv(module)
    assert train_env is not None

    class TrainEnvMissingMethod(envs.ModuleTrainingEnv):
        module: HybridExample

        def __init__(self, module: HybridExample):
            self.module = module

        def create_state(self, observations, inputs):
            pass

        def create_inputs(self, inputs):
            pass

    with pytest.raises(TypeError):
        train_env = TrainEnvMissingMethod(module)


class HybridEvalEnv(envs.ModuleEvalEnv):
    """Env over a module whose state holds a continuous position and a discrete sign."""

    module: HybridExample

    @staticmethod
    def create_state(observations, inputs):
        return HybridExample.State(y=observations["y"], sign=observations["sign"])

    @staticmethod
    def create_inputs(inputs):
        return HybridExample.Inputs(speed=inputs["speed"], ylims=(inputs["ylim_lower"], inputs["ylim_upper"]))


def _hybrid_env_input(num_times: int) -> envs.ModuleEvalEnvInput:
    """Env input that moves the position at unit speed between limits at -1 and 1."""
    time = jnp.linspace(0.0, 3.0, num_times)
    inputs = {"speed": jnp.ones(num_times), "ylim_lower": -jnp.ones(num_times), "ylim_upper": jnp.ones(num_times)}
    initial_state = {"y": jnp.asarray(0.0), "sign": jnp.asarray(1)}
    return envs.ModuleEvalEnvInput(initial_state=initial_state, inputs=inputs, time=time)


def test_eval_env_rejects_discrete_state_under_diffrax():
    """A diffrax stepper integrates every state leaf, so an env whose state holds a discrete field must not run under it.

    The default stepper of an env is a diffrax one, so this is the env that never set its stepper.
    """
    env = HybridEvalEnv(module=HybridExample())
    assert env.stepper == StepperType.DIFFRAX_TSIT5
    env_input = _hybrid_env_input(num_times=31)
    with pytest.raises(ValueError, match=r"completely continuous.*\.sign"):
        env(env_input)


def test_eval_env_steps_discrete_state_under_simple_euler():
    """The same env runs under the simple Euler stepper, which carries the discrete sign from step to step."""
    num_times = 301
    env = HybridEvalEnv(module=HybridExample(), stepper=StepperType.SIMPLE_EULER)
    env_input = _hybrid_env_input(num_times=num_times)
    sol = env(env_input)
    position = np.asarray(sol.ys["state"].y)
    sign = np.asarray(sol.ys["state"].sign)
    time_step = float(env_input.time[1] - env_input.time[0])
    assert position.shape == (num_times,)

    # The sign starts positive and flips once, when the position reaches the upper limit
    (flip_indices,) = np.nonzero(np.diff(sign))
    assert sign[0] == 1
    assert sign[-1] == -1
    assert flip_indices.size == 1
    flip_idx = int(flip_indices[0]) + 1

    # The position rises at unit speed until the flip, overshooting the limit by at most two steps, then falls
    assert np.all(np.diff(position[:flip_idx]) > 0)
    assert np.all(np.diff(position[flip_idx:]) < 0)
    assert 1.0 <= position.max() <= 1.0 + 2 * time_step

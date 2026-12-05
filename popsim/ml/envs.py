from abc import abstractmethod

import chex
import diffrax
import equinox as eqx
import jax
import xarray as xr
from jaxtyping import Array, ArrayLike, PyTree

from popsim import TimeDepModule, interp
from popsim.array_utils import forward_fill_nans
from popsim.sim_utils import SimInput
from popsim.simulate import StepperType, _diffrax_simulate, _discrete_simulate, _simple_euler_simulate

"""
Base classes for defining environments for training and evaluating modules.
"""


@chex.dataclass
class ModuleEvalEnvInput:
    initial_state: dict[str, ArrayLike] | xr.Dataset
    inputs: dict[str, ArrayLike] | xr.Dataset
    time: Array


@eqx.filter_jit
def call_module_eval_env(env: "ModuleEvalEnv", env_input: ModuleEvalEnvInput, max_step_mult: int = 10) -> diffrax.Solution:
    """Run a ModuleEvalEnv with the given input. This handles state initialization and interpolation of time-dependent inputs.

    The output at time[i] is computed from the input sample i, and a NaN input takes the last sample before it.
    The simple Euler and discrete steppers call the module only at the sample times, with the sample of each time.
    Both hold the state over the padded times at the end of a short segment, so the outputs there repeat the output of the last real time.
    The diffrax steppers pick the times of their steps and stages, so their inputs are interpolated linearly between the samples.

    Args:
        env (ModuleEvalEnv): the environment to run.
        env_input (ModuleEvalEnvInput): the input to the environment.
        max_step_mult (int, optional): the maximum number of diffeqsolve steps is the number of time steps in env_input times this quantity. Defaults to 10.

    Raises:
        ValueError: if the input types for initial_state and inputs are invalid,
            or if the stepper of the env is a diffrax one and the state holds a discrete field.

    Returns:
        diffrax.Solution: the solution of the simulation.
    """
    # Construct the initial State and Input objects.
    if not (
        (isinstance(env_input.initial_state, dict) and isinstance(env_input.inputs, dict))
        or (isinstance(env_input.initial_state, xr.Dataset) and isinstance(env_input.inputs, xr.Dataset))
    ):
        raise ValueError("Invalid input types for initial_state and inputs")
    initial_state = env.create_state(env_input.initial_state, env_input.inputs)

    inputs = env.create_inputs(env_input.inputs)

    time = env_input.time

    if env.stepper in (StepperType.SIMPLE_EULER, StepperType.DISCRETE):
        # These steppers call the module at the sample times themselves, where the hold returns the sample of that time
        inputs_interped = interp.interp(time, inputs, interp.InterpType.ZERO_ORDER_HOLD)
    else:
        # A diffrax solver picks the times of its steps, which can sit arbitrarily between the sample times
        # Its inputs must be continuous, so we forward fill the NaNs of the data and interpolate linearly between the samples
        inputs_filled = jax.tree.map(forward_fill_nans, inputs)
        inputs_interped = interp.interp(time, inputs_filled, interp.InterpType.LINEAR)

    sim_input = SimInput(
        time=time,
        initial_state=initial_state,
        inputs=inputs_interped,
    )

    if env.stepper in (StepperType.SIMPLE_EULER, StepperType.DISCRETE):
        if env.stepper == StepperType.SIMPLE_EULER:
            sol = _simple_euler_simulate(env.module, sim_input, record_state=True)
        else:
            # record_state=true partitions the state
            # External simulators may not have a state that can be partitioned, so we turn it off here
            sol = _discrete_simulate(env.module, sim_input, record_state=False)
        # Wrap in a diffrax.Solution for consistency with other steppers.
        sol = diffrax.Solution(
            t0=time[0],
            t1=time[-1],
            ts=time,
            ys=sol,
            interpolation=None,
            stats=None,
            result=None,
            solver_state=None,
            controller_state=None,
            made_jump=None,
            event_mask=None,
        )
    elif env.stepper in (StepperType.DIFFRAX_EULER, StepperType.DIFFRAX_TSIT5, StepperType.DIFFRAX_DOPRI5):
        max_steps = max_step_mult * time.size
        if env.stepper == StepperType.DIFFRAX_EULER:
            solver = diffrax.Euler()
        elif env.stepper == StepperType.DIFFRAX_TSIT5:
            solver = diffrax.Tsit5()
        elif env.stepper == StepperType.DIFFRAX_DOPRI5:
            solver = diffrax.Dopri5()
        sol = _diffrax_simulate(env.module, sim_input, max_steps=max_steps, solver=solver)
    else:
        raise ValueError(f"Unsupported stepper type: {env.stepper}")
    return sol


class ModuleEvalEnv(eqx.Module):
    module: TimeDepModule
    stepper: StepperType = eqx.field(static=True, default=StepperType.DIFFRAX_TSIT5)

    @staticmethod
    @abstractmethod
    def create_state(observations: dict[str, ArrayLike], inputs: dict[str, ArrayLike]) -> "State":  # noqa: F821
        raise NotImplementedError

    @staticmethod
    @abstractmethod
    def create_inputs(inputs: dict[str, ArrayLike]) -> "Inputs":  # noqa: F821
        raise NotImplementedError

    @eqx.filter_jit
    def __call__(self, env_input: ModuleEvalEnvInput) -> diffrax.Solution:
        return call_module_eval_env(self, env_input)


class ModuleTrainingEnv(ModuleEvalEnv):
    @abstractmethod
    def get_trainable(self) -> PyTree:
        raise NotImplementedError

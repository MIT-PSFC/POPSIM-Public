import typing
import warnings
from enum import IntEnum
from functools import partial

import diffrax
import equinox as eqx
import jax
import jax.numpy as jnp
import xarray as xr
import xarray_jax
from jaxtyping import PyTree
from loguru import logger
from xarray_jax import dims_change_on_unflatten

from popsim import TimeDepModule, config
from popsim.array_utils import min_greater_than_thresh
from popsim.field_labels import partition_discrete_cont, partition_save_no_save
from popsim.input_utils import input_specs_to_paths
from popsim.interp import InterpType, ZeroOrderHold, resolve_paths
from popsim.modules.prng import PRNGModule
from popsim.sim_utils import (
    CombinatorialCases,  # . Import is used to allow the user to import this function from this module.
    MultiCases,  # . Import is used to allow the user to import this function from this module.
    SimInput,
    make_time_base,  # noqa: F401
)
from popsim.tree_util import get_instances_from_tree_leaves, tree_transpose
from popsim.utils import steps_advance_time, time_epsilon
from popsim.xarray_utils import (
    DEFAULT_SIM_DIM_NAME,
    DEFAULT_TIME_DIM_NAME,
    run_function_with_dim_removed,
    solution_to_xarray,
    time_and_pytree_to_xarray,
)


class StepperType(IntEnum):
    SIMPLE_EULER = 0  # _simple_euler_simulate
    SIMPLE_EULER_UNIFORM = 1  # Simple Euler with uniform time step
    DIFFRAX_EULER = 2  # diffrax.Euler()
    DIFFRAX_TSIT5 = 3  # diffrax.Tsit5()
    DIFFRAX_DOPRI5 = 4  # diffrax.Dopri5()
    DISCRETE = 5  # _discrete_simulate, the module returns its next state


def _check_sim_inputs(sim_inputs: typing.Sequence[SimInput]):
    """Perform checks of the simulation inputs."""

    # If PRNGModule.State is in the state, check that the seed is unique for each simulation.
    # If not, issue a warning.
    seed_states = get_instances_from_tree_leaves(sim_inputs, PRNGModule.State)
    if len(seed_states) > 1:
        seeds = [state.seed for state in seed_states]
        if len(seeds) != len(set(seeds)):
            warnings.warn(f"Multiple simulations have the same PRNG seed. Simulation PRNG seeds: {seeds}.", stacklevel=2)

    # Make sure that sim_inputs do not have any instances of MultiCases or CombinatorialCases.
    multi_cases = get_instances_from_tree_leaves(sim_inputs, MultiCases)
    if multi_cases:
        raise ValueError(
            "MultiCases detected in simulation inputs. Recommend explicitly calling .generate_cases() on them before calling simulate."
        )

    combinatorial_cases = get_instances_from_tree_leaves(sim_inputs, CombinatorialCases)
    if combinatorial_cases:
        raise ValueError(
            "CombinatorialCases detected in simulation inputs. Recommend explicitly calling .generate_cases() on them before calling simulate."
        )


def generate_save_output(state: PyTree, inputs: PyTree, output: PyTree, record_state: bool = True) -> PyTree:
    """Generate the output data for a simulation."""
    out = {"output": output, "inputs": inputs}
    if record_state:
        out["state"] = state

    for key, val in out.items():
        save, _ = partition_save_no_save(val)
        out[key] = save
    return out


def simulate(
    module: TimeDepModule,
    sim_inputs: SimInput | typing.Sequence[SimInput],
    interp_type: InterpType = InterpType.LINEAR,
    return_xarray: bool = True,
    stepper_type: StepperType = StepperType.SIMPLE_EULER,
    record_state: bool = True,
) -> diffrax.Solution | xr.Dataset:
    """Public facing API for simulating a module.

    Args:
        module (TimeDepModule): the dynamics module to simulate.
        sim_inputs (typing.Union[SimInput, typing.Sequence[SimInput]]): simulation input.
        interp_type (InterpType, optional): interpolation method for inputs over time.
        return_xarray (bool, optional): whether to return a xr.Dataset or a diffrax.Solution. Defaults to True.
        stepper_type (StepperType, optional): stepper type to use. Defaults to StepperType.SIMPLE_EULER.
        record_state (bool, optional): whether to record the state at each time step. Defaults to True.

    Returns:
        typing.Union[diffrax.Solution, xr.Dataset]: simulation results.
    """
    if not isinstance(sim_inputs, typing.Sequence):
        sim_inputs = [sim_inputs]

    _check_sim_inputs(sim_inputs)

    # Resolve the input specifications to paths.
    sim_inputs = input_specs_to_paths(sim_inputs=sim_inputs, interp_type=interp_type)

    # Choose the simulation function based on the stepper type.
    is_diffrax = stepper_type in _DIFFRAX_SOLVERS
    if is_diffrax:
        solver = _DIFFRAX_SOLVERS[stepper_type]()

        def simulate_fun(mod, inp):
            return _diffrax_simulate(mod, inp, record_state=record_state, solver=solver)
    elif stepper_type in _SCAN_SIM_FUNCTIONS:
        step_fun = _SCAN_SIM_FUNCTIONS[stepper_type]

        def simulate_fun(mod, inp):
            return step_fun(mod, inp, record_state=record_state)
    else:
        raise ValueError("Stepper type not recognized.")

    # Vectorize the simulation inputs.
    sim_inputs_vectorized = tree_transpose(sim_inputs, DEFAULT_SIM_DIM_NAME)

    multi_sim = len(sim_inputs) > 1
    logger.info(f"Running {len(sim_inputs)} simulations.")

    # Perform the simulation.
    if multi_sim:
        sol = _vec_simulate(module, sim_inputs_vectorized, simulate_fun=simulate_fun)
    else:
        sol = simulate_fun(module, sim_inputs_vectorized)

    if not return_xarray:
        return sol
    if is_diffrax:
        return solution_to_xarray(sol, multi_simulation=multi_sim)
    return time_and_pytree_to_xarray(sim_inputs_vectorized.time, sol, multi_simulation=multi_sim)


@partial(jax.jit, static_argnames=("record_state"))
def single_step(module: TimeDepModule, state: PyTree, inputs: PyTree, dt: float, record_state: bool = True) -> tuple[PyTree, PyTree]:
    """Perform a single time step of a module. Continuous states are updated using Euler integration.

    Args:
        module (TimeDepModule): the module to simulate for a time step.
        state (PyTree): state structure of the module.
        inputs (PyTree): inputs structure of the module.
        dt (float): time step size for the Euler integration.
        record_state (bool, optional): Whether or not to record state in the output structure. Defaults to True.

    Returns:
        tuple[PyTree, PyTree]: (next_state, output_data)
    """
    # Make sure state + inputs have JAX arrays.
    state = jax.tree.map(jnp.asarray, state)
    inputs = jax.tree.map(jnp.asarray, inputs)
    # Perform a single step.
    state_next, output_data = _single_step(module, state, inputs, dt, record_state=record_state)
    return state_next, output_data


def _single_step(module: TimeDepModule, state: PyTree, inputs: PyTree, dt: float, record_state: bool = True) -> tuple[PyTree, PyTree]:
    state_out, out = module(state, inputs)

    # Partition the state output tree into continuous (float, complex, and arrays of float + complex) and discrete parts (everything else).
    # The continuous parts are assumed to be state_dot. The discrete parts are assumed to be the next state.
    discrete_state_next, state_dot = partition_discrete_cont(state_out)

    def step_fn(x, xdot):
        return x + xdot * dt if xdot is not None else None

    # Perform an Euler step on the continuous part
    continuous_state_next = jax.tree.map(step_fn, state, state_dot)

    # Combine the next continuous state with the next discrete state
    state_next = eqx.combine(discrete_state_next, continuous_state_next)

    output_data = generate_save_output(state, inputs, out, record_state=record_state)

    return state_next, output_data


@eqx.filter_jit
def _vec_simulate(module: TimeDepModule, sim_input: SimInput, simulate_fun):
    """Perform a vectorized simulation.

    Assumes stray size-1 axes are prevented beforehand (e.g. tree_transpose stacks without squeezing),
    so leaf shapes here match the single-simulation path plus the leading simulation axis.
    """
    return run_function_with_dim_removed(simulate_fun, (module, sim_input), DEFAULT_SIM_DIM_NAME, in_axes=(None, 0))


@eqx.filter_jit
def _diffrax_simulate(
    module: TimeDepModule,
    sim_input: SimInput,
    record_state: bool = True,
    max_steps: int = config["DIFFRAX_MAX_STEPS"],
    solver: diffrax.AbstractAdaptiveSolver | None = None,
) -> diffrax.Solution:
    """Function for simulating a single case using diffrax. Default solver is Tsit5.

    Raises:
        ValueError: if the state holds a discrete field, or an input is a zero-order hold.
    """
    # Diffrax integrates every state leaf, and a module returns the next value of a discrete field, not a derivative.
    # Which fields are discrete is part of the state structure, so this raises while tracing.
    discrete_state, _ = partition_discrete_cont(sim_input.initial_state)
    discrete_paths_and_leaves = jax.tree.leaves_with_path(discrete_state)
    if discrete_paths_and_leaves:
        discrete_field_names = [jax.tree_util.keystr(path) for path, _ in discrete_paths_and_leaves]
        raise ValueError(
            "State must be completely continuous when using Diffrax for the simulation, "
            f"but these state fields are discrete: {discrete_field_names}. "
            "Use StepperType.SIMPLE_EULER, or StepperType.DISCRETE for a module that returns its whole next state."
        )

    # A diffrax solver picks the times of its steps, which sit a rounding error off the sample times of the inputs,
    # and a hold evaluated just below a sample time returns the sample before for the whole step.
    held_inputs = get_instances_from_tree_leaves(sim_input.inputs, ZeroOrderHold)
    if held_inputs:
        raise ValueError(
            "Inputs must be continuous in time when using Diffrax for the simulation, "
            f"but {len(held_inputs)} of them are zero-order holds. "
            "Pick a different InterpType for Diffrax, or a different StepperType for ZERO_ORDER_HOLD."
        )

    if solver is None:
        solver = diffrax.Tsit5()

    # Diffrax internally tree-maps shape-changed leaves (e.g. stacked Runge-Kutta stages,
    # time-stacked save buffers) over the state treedef, which xarray_jax's validating
    # unflatten rejects. Run diffrax purely on flat leaves and rebuild the xarray types
    # only at the module boundary and after the solve.
    y0_leaves, state_treedef = jax.tree.flatten(sim_input.initial_state)

    def _eval_module(t, y_leaves, inputs):
        y = jax.tree.unflatten(state_treedef, y_leaves)
        inputs_resolved = resolve_paths(inputs, t)
        state_dot, out = module(y, inputs_resolved)
        return state_dot, out, inputs_resolved, y

    def module_f(t, y_leaves, inputs):
        state_dot, _, _, _ = _eval_module(t, y_leaves, inputs)
        return jax.tree.leaves(state_dot)

    # Function to save auxiliary information, returned as flat leaves (see above).
    save_treedef = None

    def saveat_fn(t, y_leaves, args):
        nonlocal save_treedef
        _, output, inputs_resolved, y = _eval_module(t, y_leaves, args)
        out = generate_save_output(y, inputs_resolved, output, record_state=record_state)
        out_leaves, save_treedef = jax.tree.flatten(out)
        return out_leaves

    # Get the minimum time step that is greater than the maximum time padding amount.
    dt0 = min_greater_than_thresh(jnp.diff(sim_input.time), jnp.max(time_epsilon(sim_input.time)))

    sol = diffrax.diffeqsolve(
        terms=diffrax.ODETerm(module_f),
        solver=solver,
        t0=sim_input.time[0],
        t1=sim_input.time[-1],
        dt0=dt0,
        y0=y0_leaves,
        args=sim_input.inputs,
        saveat=diffrax.SaveAt(ts=sim_input.time, fn=saveat_fn),
        max_steps=max_steps,
    )
    # Rebuild the saved outputs with the time dimension as the leading dimension.
    with dims_change_on_unflatten(lambda dims: (DEFAULT_TIME_DIM_NAME, *dims)):
        ys = jax.tree.unflatten(save_treedef, sol.ys)
    sol = eqx.tree_at(lambda s: s.ys, sol, ys)
    return sol


@eqx.filter_jit
def _simple_euler_simulate_uniform_timestep(module: TimeDepModule, sim_input: SimInput, record_state: bool = True) -> PyTree:
    """Function for simulating a single case using simple Euler integration with uniform time steps."""
    dts = jnp.diff(sim_input.time)
    # Check dts are all equal.
    if jax.config.jax_enable_x64:
        dt_epsilon = 1e-10
    else:
        dt_epsilon = 1e-6

    dts = eqx.error_if(dts, jnp.any(jnp.abs(dts - dts[0]) > dt_epsilon), "Time steps must be uniform.")

    dt = dts[0]

    def _step(carry, t):
        """Perform a single Euler step."""
        state = carry
        inputs_resolved = resolve_paths(sim_input.inputs, t)
        state_next, outputs = _single_step(module, state, inputs_resolved, dt, record_state=record_state)
        return state_next, outputs

    # xarray_jax.scan flattens the per-step outputs and unflattens the stacked
    # result with the time dimension prepended, keeping dims consistent with data.
    _, outputs = xarray_jax.scan(_step, sim_input.initial_state, dim=DEFAULT_TIME_DIM_NAME, xs=sim_input.time)
    return outputs


def _state_held_over_padding(advances, state_next: PyTree, state: PyTree) -> PyTree:
    """state_next where the step advances time, else state, leaf by leaf"""
    return jax.tree.map(lambda leaf_next, leaf_held: jnp.where(advances, leaf_next, leaf_held), state_next, state)


@eqx.filter_jit
def _simple_euler_simulate(module: TimeDepModule, sim_input: SimInput, record_state: bool = True) -> PyTree:
    """Function for simulating a single case using Euler integration with non-uniform time steps.

    The state, discrete fields included, is held over every step that does not advance time,
    such as the padding steps of a forward-filled segment end, where every output repeats that of the last real time.
    """
    # Watch out for cases where a big dt can cause numerical instability
    # Consider how Diffrax solves that issue by having a separate time-stepping timebase
    # and then interpolating to the output timebase.
    dts = jnp.diff(sim_input.time)

    def _step(carry, timing_info):
        """Perform a single Euler step."""
        state = carry
        inputs_resolved = resolve_paths(sim_input.inputs, timing_info["ts"])
        state_stepped, outputs = _single_step(module, state, inputs_resolved, timing_info["dts"], record_state=record_state)
        state_next = _state_held_over_padding(timing_info["advances"], state_stepped, state)
        return state_next, outputs

    dts_padded = jnp.concatenate([dts, jnp.array([time_epsilon(sim_input.time[0])])], axis=0)  # Pad dts to match time size.
    advances = steps_advance_time(sim_input.time)
    timing_info = {"ts": sim_input.time, "dts": dts_padded, "advances": advances}
    # xarray_jax.scan flattens the per-step outputs and unflattens the stacked
    # result with the time dimension prepended, keeping dims consistent with data.
    _, outputs = xarray_jax.scan(_step, sim_input.initial_state, dim=DEFAULT_TIME_DIM_NAME, xs=timing_info)
    return outputs


@eqx.filter_jit
def _discrete_simulate(module: TimeDepModule, sim_input: SimInput, record_state: bool = True) -> PyTree:
    """Function for simulating a single case whose module returns its next state.

    Nothing is integrated in time and the state is never partitioned,
    so the state can be any PyTree, such as the state of an external simulator that steps itself.
    The module is called once per time of sim_input, each call advancing the state to the next time.
    The state is held over every step that does not advance time, such as the padding steps of a forward-filled segment end.
    The module is still called there, on the state and inputs of the last real time, so every output repeats that of the last real time.
    """

    def _step(carry, timing_info):
        """Perform a single step of the module."""
        state = carry
        inputs_resolved = resolve_paths(sim_input.inputs, timing_info["ts"])
        state_stepped, out = module(state, inputs_resolved)
        state_next = _state_held_over_padding(timing_info["advances"], state_stepped, state)
        outputs = generate_save_output(state, inputs_resolved, out, record_state=record_state)
        return state_next, outputs

    advances = steps_advance_time(sim_input.time)
    timing_info = {"ts": sim_input.time, "advances": advances}
    _, outputs = xarray_jax.scan(_step, sim_input.initial_state, dim=DEFAULT_TIME_DIM_NAME, xs=timing_info)
    return outputs


# Defined after the simulation functions so the references resolve at import time.
_SCAN_SIM_FUNCTIONS = {
    StepperType.SIMPLE_EULER: _simple_euler_simulate,
    StepperType.SIMPLE_EULER_UNIFORM: _simple_euler_simulate_uniform_timestep,
    StepperType.DISCRETE: _discrete_simulate,
}
_DIFFRAX_SOLVERS = {
    StepperType.DIFFRAX_EULER: diffrax.Euler,
    StepperType.DIFFRAX_TSIT5: diffrax.Tsit5,
    StepperType.DIFFRAX_DOPRI5: diffrax.Dopri5,
}

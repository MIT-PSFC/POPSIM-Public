import typing

import chex
import jax
import jax.numpy as jnp
import numpy as np
import pytest
import xarray as xr
from jaxtyping import Array

from popsim import TimeDepModule, discrete_time_field, simulate
from popsim.input_utils import input_specs_to_paths
from popsim.interp import InterpType, interp
from popsim.ml.utils import pad_time_with_epsilon
from popsim.modules.module_examples import DiscreteTimeExample, ExampleDisruptedState, HybridExample, InputEcho, InputIntegrator
from popsim.sim_utils import make_time_base
from popsim.simulate import SimInput, StepperType, _simple_euler_simulate, _simple_euler_simulate_uniform_timestep
from popsim.tests.figures import save_dark_figure
from popsim.tests.input_alignment import alignment_time_and_input, forward_euler_sum, input_alignment_figure
from popsim.tree_util import tree_transpose
from popsim.xarray_utils import DEFAULT_SIM_DIM_NAME, solution_to_xarray, time_and_pytree_to_xarray


class ContinuousTimeModule(TimeDepModule):
    @chex.dataclass
    class Config:
        pass

    @chex.dataclass
    class State:
        x1: float
        x2: float

    @chex.dataclass
    class Output:
        y: float

    @chex.dataclass
    class Inputs:
        z: float = 0.0

    config: Config

    def __init__(self, config):
        self.config = config

    def __call__(self, state: State, inputs: Inputs) -> tuple[State, Output]:
        state_dot = ContinuousTimeModule.State(x1=-state.x1, x2=-1.0 * state.x2)
        out = ContinuousTimeModule.Output(y=xr.apply_ufunc(jnp.abs, state.x1))
        return state_dot, out

@pytest.fixture
def pure_continuous_time_module():
    module = ContinuousTimeModule(config=ContinuousTimeModule.Config())
    initial_state = ContinuousTimeModule.State(x1=-1.0, x2=1.0)
    return module, initial_state

@pytest.fixture
def pure_discrete_time_module():
    module = DiscreteTimeExample(config=DiscreteTimeExample.Config(disruptivity_threshold=0.9))
    time_base = simulate.make_time_base(0.0, 1.0, 1e-3)
    initial_state = DiscreteTimeExample.State(disrupted_state=ExampleDisruptedState.NOT_DISRUPTED)
    inputs = DiscreteTimeExample.Inputs(disruptivity={0.0: 0.1, 0.5: 1.0, 0.75: 0.0})  # Time-dependent disruptivity.
    return module, time_base, initial_state, inputs

@pytest.fixture
def hybrid_time_module():
    module = HybridExample()
    time_base = simulate.make_time_base(0.0, 10.0, 1e-3)
    initial_state = HybridExample.State(y=0.0, sign=1)
    final_lim_mag = 0.01
    inputs = HybridExample.Inputs(speed=1.0, ylims=({0.0: -1.0, 10.0: -final_lim_mag}, {0.0: 1.0, 10.0: final_lim_mag}))
    return module, time_base, initial_state, inputs

@pytest.fixture
def xarray_partial_state():
    module = ContinuousTimeModule(config=ContinuousTimeModule.Config())
    initial_state = ContinuousTimeModule.State(x1=-1.0, x2=xr.DataArray(jnp.array([1.0, 2.0]), dims=["dim1"]))
    return module, initial_state

@pytest.mark.parametrize("return_xarray", [True, False])
@pytest.mark.parametrize("stepper_type", [StepperType.SIMPLE_EULER, StepperType.DIFFRAX_TSIT5])
@pytest.mark.parametrize("multi_sim", [True, False])
def test_simulate_continuous_module(pure_continuous_time_module, return_xarray, stepper_type, multi_sim):
    module, initial_state = pure_continuous_time_module

    time_base = simulate.make_time_base(0.0, 10.0, 1e-3)

    if multi_sim:
        sim_inputs = [SimInput(time=time_base, initial_state=initial_state, inputs=ContinuousTimeModule.Inputs(z=0.0)), SimInput(time=time_base, initial_state=initial_state, inputs=ContinuousTimeModule.Inputs(z=1.0))]
    else:
        sim_inputs = SimInput(time=time_base, initial_state=initial_state, inputs=ContinuousTimeModule.Inputs(z=0.0))

    sol = simulate.simulate(module, sim_inputs, return_xarray=return_xarray, stepper_type=stepper_type)

    # In the cases where we don't return an xarray, convert the solution to an xarray for comparison.
    if return_xarray == False:
        if stepper_type in (simulate.StepperType.SIMPLE_EULER, simulate.StepperType.SIMPLE_EULER_UNIFORM):
            sol = time_and_pytree_to_xarray(time_base, sol, multi_simulation=multi_sim)
        elif stepper_type in (simulate.StepperType.DIFFRAX_EULER, simulate.StepperType.DIFFRAX_TSIT5, simulate.StepperType.DIFFRAX_DOPRI5):
            sol = solution_to_xarray(sol, multi_simulation=multi_sim)
        else:
            raise ValueError("Stepper type not recognized.")


    # After 10 seconds, expect a significant amount of exponential decay of the state.
    assert (jnp.abs(sol["state.x1"].isel(time=-1).values) < 1.1 * jnp.exp(-jnp.max(time_base)) * jnp.abs(initial_state.x1)).all()

    # Expect that y is the absolute value of x.
    assert jnp.allclose(sol["output.y"].values, jnp.abs(sol["state.x1"].values))

    # If multi_sim, check that there is a simulation dimension.
    if multi_sim:
        assert DEFAULT_SIM_DIM_NAME in sol.dims


@pytest.mark.parametrize("return_xarray", [True, False])
@pytest.mark.parametrize("stepper_type", [StepperType.SIMPLE_EULER, StepperType.DIFFRAX_TSIT5])
@pytest.mark.parametrize("multi_sim", [True, False])
def test_simulate_discrete(pure_discrete_time_module, return_xarray, stepper_type, multi_sim):
    module, time_base, initial_state, inputs = pure_discrete_time_module

    sim_inputs = SimInput(time=time_base, initial_state=initial_state, inputs=inputs)
    if multi_sim:
        sim_inputs = [sim_inputs, sim_inputs]

    # Expect an error if the stepper type is Diffrax.
    if stepper_type in [simulate.StepperType.DIFFRAX_EULER, simulate.StepperType.DIFFRAX_TSIT5, simulate.StepperType.DIFFRAX_DOPRI5]:
        with pytest.raises(ValueError, match="completely continuous"):
            sol = simulate.simulate(module, sim_inputs, stepper_type=stepper_type, return_xarray=return_xarray)
        return
    else:
        sol = simulate.simulate(module, sim_inputs, stepper_type=stepper_type, return_xarray=return_xarray)

    # In the cases where we don't return an xarray, convert the solution to an xarray for comparison.
    if return_xarray == False:
        if stepper_type in (simulate.StepperType.SIMPLE_EULER, simulate.StepperType.SIMPLE_EULER_UNIFORM):
            sol = time_and_pytree_to_xarray(time_base, sol, multi_simulation=multi_sim)
        elif stepper_type in (simulate.StepperType.DIFFRAX_EULER, simulate.StepperType.DIFFRAX_TSIT5, simulate.StepperType.DIFFRAX_DOPRI5):
            sol = solution_to_xarray(sol, multi_simulation=multi_sim)
        else:
            raise ValueError("Stepper type not recognized.")

    # Check not disrupted at the start.
    assert (sol["state.disrupted_state"].sel(time=slice(0.0, 0.4)) == ExampleDisruptedState.NOT_DISRUPTED).all()

    # Check disrupted for the latter half.
    assert (sol["state.disrupted_state"].sel(time=slice(0.5, 1.0)) == ExampleDisruptedState.DISRUPTED).all()

@pytest.mark.parametrize("return_xarray", [True, False])
@pytest.mark.parametrize("stepper_type", [StepperType.SIMPLE_EULER, StepperType.DIFFRAX_TSIT5])
@pytest.mark.parametrize("multi_sim", [True, False])
def test_simulate_hybrid_module(hybrid_time_module, return_xarray, stepper_type, multi_sim):
    module, time_base, initial_state, inputs = hybrid_time_module
    sim_inputs = SimInput(time=time_base, initial_state=initial_state, inputs=inputs)
    if multi_sim:
        sim_inputs = [sim_inputs, sim_inputs]

    # Expect an error if the stepper type is Diffrax.
    if stepper_type in [simulate.StepperType.DIFFRAX_EULER, simulate.StepperType.DIFFRAX_TSIT5, simulate.StepperType.DIFFRAX_DOPRI5]:
        with pytest.raises(ValueError, match="completely continuous"):
            sol = simulate.simulate(module, sim_inputs, stepper_type=stepper_type, return_xarray=return_xarray)
        return
    else:
        sol = simulate.simulate(module, sim_inputs, stepper_type=stepper_type, return_xarray=return_xarray)

    # In the cases where we don't return an xarray, convert the solution to an xarray for comparison.
    if return_xarray == False:
        if stepper_type in (simulate.StepperType.SIMPLE_EULER, simulate.StepperType.SIMPLE_EULER_UNIFORM):
            sol = time_and_pytree_to_xarray(time_base, sol, multi_simulation=multi_sim)
        elif stepper_type in (simulate.StepperType.DIFFRAX_EULER, simulate.StepperType.DIFFRAX_TSIT5, simulate.StepperType.DIFFRAX_DOPRI5):
            sol = solution_to_xarray(sol, multi_simulation=multi_sim)
        else:
            raise ValueError("Stepper type not recognized.")

    pad = 0.01
    assert (sol["state.y"] <= sol["inputs.ylims.1"] + pad).all()

    # If multi_sim, check that there is a simulation dimension.
    if multi_sim:
        assert DEFAULT_SIM_DIM_NAME in sol.dims

@pytest.mark.parametrize("stepper_type", [StepperType.SIMPLE_EULER, StepperType.DIFFRAX_TSIT5])
@pytest.mark.parametrize("multi_sim", [True, False])
def test_xarray_partial_state(xarray_partial_state, stepper_type, multi_sim):
    module, initial_state = xarray_partial_state
    time_base = simulate.make_time_base(0.0, 10.0, 1e-3)
    if multi_sim:
        sim_inputs = [SimInput(time=time_base, initial_state=initial_state, inputs=ContinuousTimeModule.Inputs(z=0.0)), SimInput(time=time_base, initial_state=initial_state, inputs=ContinuousTimeModule.Inputs(z=1.0))]
    else:
        sim_inputs = SimInput(time=time_base, initial_state=initial_state, inputs=ContinuousTimeModule.Inputs(z=0.0))

    sol = simulate.simulate(module, sim_inputs, return_xarray=True, stepper_type=stepper_type)

    if multi_sim:
        assert sol["state.x1"].dims == (DEFAULT_SIM_DIM_NAME, "time")
        assert sol["state.x2"].dims == (DEFAULT_SIM_DIM_NAME, "time", "dim1")
    else:
        assert sol["state.x1"].dims == ("time", )
        assert sol["state.x2"].dims == ("time", "dim1")

def test_disable_record_state():
    """
    Test a module where recording the state would result OOM to see if disabling record_state works.
    """

    class MemoryHogExample(TimeDepModule):

        @chex.dataclass
        class State:
            big_array: Array = discrete_time_field()

        @chex.dataclass
        class Inputs:
            pass

        @chex.dataclass
        class Output:
            out: float

        def __call__(
            self, state: "MemoryHogExample.State", inputs: "MemoryHogExample.Inputs"
        ) -> tuple["MemoryHogExample.State", "MemoryHogExample.Output"]:
            state_out = MemoryHogExample.State(big_array=state.big_array)
            out = MemoryHogExample.Output(out=state.big_array[0])
            return state_out, out

    # 800MB array.
    array_size = int(1e8 if jax.config.jax_enable_x64 else 2e8)
    state = MemoryHogExample.State(big_array=jnp.ones(array_size))
    assert state.big_array.nbytes == 8e8

    # 800MB * 50 time steps = 80GB (should crash most computers).
    ts = jnp.linspace(0, 1, 100)

    module = MemoryHogExample()

    out = simulate.simulate(module, SimInput(time=ts, initial_state=state, inputs=MemoryHogExample.Inputs()), record_state=False)

def test_run_single_timestep(hybrid_time_module):
    module, time_base, initial_state, inputs = hybrid_time_module
    n_steps = time_base.size - 1
    dts = jnp.diff(time_base)
    state = initial_state
    inputs = HybridExample.Inputs(speed=1.0, ylims=(-1.0, 1.0))

    for i in range(n_steps):
        state, _ = simulate.single_step(module, state, inputs, dts[i])

    # Test that the final time step is the same as if we call simulate.simulate.
    out = simulate.simulate(module, SimInput(time=time_base, initial_state=initial_state, inputs=inputs), stepper_type=simulate.StepperType.SIMPLE_EULER, return_xarray=False)

    assert out["state"].y[-1] == state.y
    assert out["state"].sign[-1] == state.sign

def test_run_single_timestep_uniform(hybrid_time_module):
    module, time_base, initial_state, inputs = hybrid_time_module
    n_steps = time_base.size - 1
    dt = time_base[1] - time_base[0]
    state = initial_state
    inputs = HybridExample.Inputs(speed=1.0, ylims=(-1.0, 1.0))

    for _ in range(n_steps):
        state, _ = simulate.single_step(module, state, inputs, dt)

    # Test that the final time step is the same as if we call simulate.simulate.
    out = simulate.simulate(module, SimInput(time=time_base, initial_state=initial_state, inputs=inputs), stepper_type=simulate.StepperType.SIMPLE_EULER_UNIFORM, return_xarray=False)

    assert out["state"].y[-1] == state.y
    assert out["state"].sign[-1] == state.sign

def test_simple_euler_simulate_variable_timestep_match(pure_continuous_time_module):
    # Ensure the variable time step produces the same output as the original fixed time step implementation
    module, initial_state = pure_continuous_time_module
    dt = 0.01
    t_final = 10.0
    time_base = make_time_base(0.0, t_final, dt)

    sim_inputs = SimInput(
        time=time_base,
        initial_state=initial_state,
        inputs=ContinuousTimeModule.Inputs(z=0.0),
    )

    def _simulate(simulate_fun, sim_inputs):
        if not isinstance(sim_inputs, typing.Sequence):
            sim_inputs = [sim_inputs]
        sim_inputs = input_specs_to_paths(sim_inputs=sim_inputs, interp_type=InterpType.LINEAR)
        sim_inputs_vectorized = tree_transpose(sim_inputs, DEFAULT_SIM_DIM_NAME)
        sol = simulate_fun(module, sim_inputs_vectorized)
        return time_and_pytree_to_xarray(sim_inputs_vectorized.time, sol)

    sol_fixed = _simulate(_simple_euler_simulate_uniform_timestep, sim_inputs)
    sol_variable = _simulate(_simple_euler_simulate, sim_inputs)

    assert jnp.allclose(sol_fixed["state.x1"].values, sol_variable["state.x1"].values)
    assert jnp.allclose(sol_fixed["state.x2"].values, sol_variable["state.x2"].values)
    assert jnp.allclose(sol_fixed["output.y"].values, sol_variable["output.y"].values)

def test_simple_euler_simulate_epsilon_dt(pure_continuous_time_module):
    # Ensure epsilon timesteps at the end of a uniform simulation don't cause stuff to get too wonky
    module, initial_state = pure_continuous_time_module
    dt = 0.01
    t_final = 10.0
    normal_times = make_time_base(0.0, t_final, dt)
    nan_times = jnp.ones((10,)) * jnp.nan
    time_base = pad_time_with_epsilon(jnp.concatenate([normal_times, nan_times]))

    sim_inputs = SimInput(
        time=time_base,
        initial_state=initial_state,
        inputs=ContinuousTimeModule.Inputs(z=0.0),
    )

    def _simulate(simulate_fun, sim_inputs):
        if not isinstance(sim_inputs, typing.Sequence):
            sim_inputs = [sim_inputs]
        sim_inputs = input_specs_to_paths(sim_inputs=sim_inputs, interp_type=InterpType.LINEAR)
        sim_inputs_vectorized = tree_transpose(sim_inputs, DEFAULT_SIM_DIM_NAME)
        sol = simulate_fun(module, sim_inputs_vectorized)
        return time_and_pytree_to_xarray(sim_inputs_vectorized.time, sol)

    sol = _simulate(_simple_euler_simulate, sim_inputs)

    # Ensure no nans in output
    assert not jnp.isnan(sol["state.x1"].data).any()
    assert not jnp.isnan(sol["state.x2"].data).any()
    assert not jnp.isnan(sol["output.y"].data).any()

    # Ensure the values in the nan section are close-ish to the final value of the normal section
    last_normal_index = normal_times.size - 1
    ref_x1 = sol["state.x1"].isel(time=last_normal_index).values
    ref_x2 = sol["state.x2"].isel(time=last_normal_index).values

    sol_x1 = sol["state.x1"].isel(time=slice(last_normal_index + 1, None)).values
    sol_x2 = sol["state.x2"].isel(time=slice(last_normal_index + 1, None)).values

    assert jnp.allclose(sol_x1, ref_x1, rtol=1e-5, atol=1e-5)
    assert jnp.allclose(sol_x2, ref_x2, rtol=1e-5, atol=1e-5)

class SizeOneOutputModule(TimeDepModule):
    """Module whose output has a raw array leaf with a size-1 dimension."""

    @chex.dataclass
    class Config:
        pass

    @chex.dataclass
    class State:
        x: float

    @chex.dataclass
    class Output:
        y: Array

    @chex.dataclass
    class Inputs:
        z: float = 0.0

    config: Config

    def __init__(self, config):
        self.config = config

    def __call__(self, state: State, inputs: Inputs) -> tuple[State, Output]:
        state_dot = SizeOneOutputModule.State(x=-state.x)
        out = SizeOneOutputModule.Output(y=jnp.reshape(state.x * 2.0, (1,)))
        return state_dot, out


def test_multi_sim_output_shapes_match_single_sim():
    """A module whose output contains a raw array leaf with a size-1 dimension
    should produce the same per-sim leaf shapes when run with 1 sim and N sims.
    The multi-sim path shouldn't squeeze output leaves, so shapes must only
    differ by the leading simulation dimension.
    """
    module = SizeOneOutputModule(config=SizeOneOutputModule.Config())
    time_base = make_time_base(0.0, 1.0, 0.1)

    def make_sim_input(x0):
        return SimInput(time=time_base, initial_state=SizeOneOutputModule.State(x=x0), inputs=SizeOneOutputModule.Inputs())

    sol_single = simulate.simulate(module, make_sim_input(1.0), return_xarray=False)
    sol_multi = simulate.simulate(module, [make_sim_input(1.0), make_sim_input(2.0)], return_xarray=False)

    # The size-1 output dimension survives in both cases
    assert sol_single["output"].y.shape == (time_base.size, 1)
    assert sol_multi["output"].y.shape == (2, time_base.size, 1)

    # Every multi-sim leaf is the single-sim leaf shape plus the leading simulation axis
    single_leaves = jax.tree.leaves(sol_single)
    multi_leaves = jax.tree.leaves(sol_multi)
    assert len(single_leaves) == len(multi_leaves)
    for single_leaf, multi_leaf in zip(single_leaves, multi_leaves, strict=True):
        assert multi_leaf.shape == (2, *single_leaf.shape)


def test_shape_one_inputs_keep_shape_through_vectorization():
    """Inputs given as shape (1,) arrays should keep that shape when seen inside
    the module, for both single-sim and multi-sim runs.
    """
    module = ContinuousTimeModule(config=ContinuousTimeModule.Config())
    initial_state = ContinuousTimeModule.State(x1=-1.0, x2=1.0)
    time_base = make_time_base(0.0, 1.0, 0.1)

    def make_sim_input(z):
        return SimInput(time=time_base, initial_state=initial_state, inputs=ContinuousTimeModule.Inputs(z=z))

    # The recorded resolved inputs reflect the shape the module sees at each step
    sol_single = simulate.simulate(module, make_sim_input(jnp.ones(1)), return_xarray=False)
    assert sol_single["inputs"].z.shape == (time_base.size, 1)

    sol_multi = simulate.simulate(module, [make_sim_input(jnp.ones(1)), make_sim_input(jnp.zeros(1))], return_xarray=False)
    assert sol_multi["inputs"].z.shape == (2, time_base.size, 1)
    assert jnp.allclose(sol_multi["inputs"].z[0], 1.0)
    assert jnp.allclose(sol_multi["inputs"].z[1], 0.0)


def test_scalar_inputs_unchanged_by_stacking():
    """Inputs given as plain scalars should behave as per-sim slices inside
    the module and result in unchanged output dataset shapes.
    """
    module = ContinuousTimeModule(config=ContinuousTimeModule.Config())
    initial_state = ContinuousTimeModule.State(x1=-1.0, x2=1.0)
    time_base = make_time_base(0.0, 1.0, 0.1)

    def make_sim_input(z):
        return SimInput(time=time_base, initial_state=initial_state, inputs=ContinuousTimeModule.Inputs(z=z))

    sol_single = simulate.simulate(module, make_sim_input(0.5))
    assert sol_single["inputs.z"].dims == ("time",)
    assert jnp.allclose(sol_single["inputs.z"].values, 0.5)

    sol_multi = simulate.simulate(module, [make_sim_input(0.5), make_sim_input(1.5)])
    assert sol_multi["inputs.z"].dims == (DEFAULT_SIM_DIM_NAME, "time")
    assert jnp.allclose(sol_multi["inputs.z"].sel({DEFAULT_SIM_DIM_NAME: 0}).values, 0.5)
    assert jnp.allclose(sol_multi["inputs.z"].sel({DEFAULT_SIM_DIM_NAME: 1}).values, 1.5)


def test_discrete_stepper_carries_returned_state():
    """The DISCRETE stepper takes what a module returns as its next state, a field without the discrete label included."""

    class DoublingModule(TimeDepModule):
        @chex.dataclass
        class State:
            x: Array

        @chex.dataclass
        class Inputs:
            pass

        @chex.dataclass
        class Output:
            y: Array

        def __call__(self, state: "DoublingModule.State", inputs: "DoublingModule.Inputs") -> tuple["DoublingModule.State", "DoublingModule.Output"]:
            state_next = DoublingModule.State(x=2.0 * state.x)
            return state_next, DoublingModule.Output(y=state.x)

    ts = jnp.linspace(0.0, 1.0, 6)
    sim_input = SimInput(time=ts, initial_state=DoublingModule.State(x=jnp.ones(2)), inputs=DoublingModule.Inputs())
    out = simulate.simulate(DoublingModule(), sim_input, stepper_type=StepperType.DISCRETE, return_xarray=False)
    expected = 2.0 ** jnp.arange(6)
    assert jnp.allclose(out["output"].y, expected[:, jnp.newaxis] * jnp.ones(2))
    assert jnp.allclose(out["state"].x, out["output"].y)


def test_discrete_field_of_substate_in_dict_carried_not_integrated():
    """A discrete field of a state held in a dict is the next value under simple Euler, and diffrax refuses the state"""

    class HybridPair(TimeDepModule):
        """Two HybridExample states in a dict, each bouncing between -1 and 1"""

        @chex.dataclass
        class State:
            children: dict

        @chex.dataclass
        class Inputs:
            speed: float

        @chex.dataclass
        class Output:
            pass

        def __call__(self, state: "HybridPair.State", inputs: "HybridPair.Inputs") -> tuple["HybridPair.State", "HybridPair.Output"]:
            child_module = HybridExample()
            child_inputs = HybridExample.Inputs(speed=inputs.speed, ylims=(-1.0, 1.0))
            children_out = {}
            for name, child_state in state.children.items():
                child_state_out, _ = child_module(child_state, child_inputs)
                children_out[name] = child_state_out
            return HybridPair.State(children=children_out), HybridPair.Output()

    time_base = simulate.make_time_base(0.0, 3.0, 1e-2)
    children = {"rising": HybridExample.State(y=0.0, sign=1), "falling": HybridExample.State(y=0.0, sign=-1)}
    initial_state = HybridPair.State(children=children)
    sim_input = SimInput(time=time_base, initial_state=initial_state, inputs=HybridPair.Inputs(speed=1.0))

    out = simulate.simulate(HybridPair(), sim_input, stepper_type=StepperType.SIMPLE_EULER, return_xarray=False)
    sign_rising = out["state"].children["rising"].sign
    sign_falling = out["state"].children["falling"].sign
    position_rising = out["state"].children["rising"].y
    # An integrated sign would drift off 1 by the time step every step
    assert jnp.all(jnp.abs(sign_rising) == 1)
    assert jnp.all(jnp.abs(sign_falling) == 1)
    assert int(sign_rising[0]) == 1
    assert int(sign_rising[-1]) == -1
    assert int(sign_falling[0]) == -1
    assert int(sign_falling[-1]) == 1
    assert float(jnp.max(position_rising)) < 1.05

    with pytest.raises(ValueError, match=r"completely continuous.*rising.*sign"):
        simulate.simulate(HybridPair(), sim_input, stepper_type=StepperType.DIFFRAX_TSIT5, return_xarray=False)


class TestInputTimeAlignment:
    """Check that the module call at time[i] receives the input sample i, through the paths simulate builds from the user inputs"""

    @pytest.mark.parametrize(
        "stepper_type, uniform_time, interp_type",
        [
            (StepperType.SIMPLE_EULER, False, InterpType.ZERO_ORDER_HOLD),
            (StepperType.SIMPLE_EULER, False, InterpType.LINEAR),
            (StepperType.SIMPLE_EULER_UNIFORM, True, InterpType.ZERO_ORDER_HOLD),
            (StepperType.SIMPLE_EULER_UNIFORM, True, InterpType.LINEAR),
            (StepperType.DISCRETE, False, InterpType.ZERO_ORDER_HOLD),
            (StepperType.DISCRETE, False, InterpType.LINEAR),
            (StepperType.DIFFRAX_EULER, True, InterpType.LINEAR),
        ],
    )
    def test_module_receives_input_sample_of_each_step(self, stepper_type, uniform_time, interp_type):
        time, input_samples = alignment_time_and_input(uniform_time)
        input_path = interp(time, jnp.asarray(input_samples), interp_type)
        initial_state = InputIntegrator.State(x=jnp.asarray(0.5))
        inputs = InputIntegrator.Inputs(u=input_path)
        sim_input = SimInput(time=time, initial_state=initial_state, inputs=inputs)
        ds = simulate.simulate(InputIntegrator(), sim_input, interp_type=interp_type, stepper_type=stepper_type)
        if interp_type == InterpType.ZERO_ORDER_HOLD:
            np.testing.assert_array_equal(ds["output.u_seen"].values, input_samples)
            np.testing.assert_array_equal(ds["inputs.u"].values, input_samples)
        else:
            # A linear path reaches the sample at its time up to the rounding of the interpolation
            np.testing.assert_allclose(ds["output.u_seen"].values, input_samples, rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(ds["inputs.u"].values, input_samples, rtol=1e-12, atol=1e-12)

    @pytest.mark.parametrize(
        "stepper_type, uniform_time, interp_type",
        [
            (StepperType.SIMPLE_EULER, False, InterpType.ZERO_ORDER_HOLD),
            (StepperType.SIMPLE_EULER, False, InterpType.LINEAR),
            (StepperType.SIMPLE_EULER_UNIFORM, True, InterpType.ZERO_ORDER_HOLD),
            (StepperType.DIFFRAX_EULER, True, InterpType.LINEAR),
        ],
    )
    def test_integrator_state_matches_forward_euler_sum(self, stepper_type, uniform_time, interp_type, output_dir):
        """x[n] = x[0] + sum over i < n of (time[i+1] - time[i]) u[i], the sum a one-sample shift of the input changes"""
        time, input_samples = alignment_time_and_input(uniform_time)
        state_initial = 0.5
        input_path = interp(time, jnp.asarray(input_samples), interp_type)
        initial_state = InputIntegrator.State(x=jnp.asarray(state_initial))
        inputs = InputIntegrator.Inputs(u=input_path)
        sim_input = SimInput(time=time, initial_state=initial_state, inputs=inputs)
        ds = simulate.simulate(InputIntegrator(), sim_input, interp_type=interp_type, stepper_type=stepper_type)
        state = ds["state.x"].values
        state_expected = forward_euler_sum(time, input_samples, state_initial)
        np.testing.assert_allclose(state, state_expected, rtol=1e-10, atol=1e-10)

        # The state an input one sample late leads to is far from it, so the comparison above tells the two apart
        input_one_sample_late = np.concatenate([input_samples[:1], input_samples[:-1]])
        state_input_late = forward_euler_sum(time, input_one_sample_late, state_initial)
        assert np.max(np.abs(state_input_late - state_expected)) > 0.1

        fig = input_alignment_figure(
            time,
            input_samples,
            ds["output.u_seen"].values,
            title=f"simulate, {stepper_type.name}, {interp_type.name} inputs: integrator dx/dt = u",
            input_held=interp_type == InterpType.ZERO_ORDER_HOLD,
            state=state,
            state_expected=state_expected,
            state_expected_label="forward Euler sum of the input given",
            state_contrast=state_input_late,
            state_contrast_label="forward Euler sum of the input one sample late",
        )
        save_dark_figure(fig, output_dir / f"integrator_{stepper_type.name}_{interp_type.name}.png")

    @pytest.mark.parametrize("stepper_type", [StepperType.DIFFRAX_EULER, StepperType.DIFFRAX_TSIT5, StepperType.DIFFRAX_DOPRI5])
    def test_diffrax_stepper_refuses_held_inputs(self, stepper_type):
        """A diffrax solver picks the times of its steps, and a hold hands a step that starts just below a sample time the sample before"""
        time, input_samples = alignment_time_and_input(uniform_time=True)
        input_path = interp(time, jnp.asarray(input_samples), InterpType.ZERO_ORDER_HOLD)
        initial_state = InputIntegrator.State(x=jnp.asarray(0.5))
        inputs = InputIntegrator.Inputs(u=input_path)
        sim_input = SimInput(time=time, initial_state=initial_state, inputs=inputs)
        with pytest.raises(ValueError, match="continuous in time"):
            simulate.simulate(InputIntegrator(), sim_input, interp_type=InterpType.ZERO_ORDER_HOLD, stepper_type=stepper_type)

    @pytest.mark.parametrize("stepper_type", [StepperType.DISCRETE, StepperType.SIMPLE_EULER])
    def test_discrete_module_echoes_input_of_each_step(self, stepper_type, output_dir):
        """A module that outputs its input returns sample i at time[i], and carries it into the state of the next step"""
        time, input_samples = alignment_time_and_input(uniform_time=False)
        state_initial = -3.0
        input_path = interp(time, jnp.asarray(input_samples), InterpType.ZERO_ORDER_HOLD)
        initial_state = InputEcho.State(previous_input=jnp.asarray(state_initial))
        inputs = InputEcho.Inputs(u=input_path)
        sim_input = SimInput(time=time, initial_state=initial_state, inputs=inputs)
        ds = simulate.simulate(InputEcho(), sim_input, interp_type=InterpType.ZERO_ORDER_HOLD, stepper_type=stepper_type)
        echo = ds["output.echo"].values
        previous_input = ds["state.previous_input"].values
        np.testing.assert_array_equal(echo, input_samples)
        previous_input_expected = np.concatenate([[state_initial], input_samples[:-1]])
        np.testing.assert_array_equal(previous_input, previous_input_expected)

        fig = input_alignment_figure(
            time,
            input_samples,
            echo,
            title=f"simulate, {stepper_type.name}: module that outputs its input",
            state=previous_input,
            state_expected=previous_input_expected,
            state_expected_label="input of the step before (the carried state)",
        )
        save_dark_figure(fig, output_dir / f"echo_{stepper_type.name}.png")

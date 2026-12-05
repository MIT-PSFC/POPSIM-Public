import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import pytest

import popsim.ml.envs as envs
from popsim.ml.utils import pad_time_with_epsilon
from popsim.modules.module_examples import CallCounter, HybridExample, InputEcho, InputIntegrator
from popsim.simulate import StepperType
from popsim.tests.figures import COLOR_GIVEN, COLOR_REFERENCE, COLOR_RESULT, save_dark_figure
from popsim.tests.input_alignment import InputIntegratorEnv, alignment_time_and_input, forward_euler_sum, input_alignment_figure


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


class InputEchoEnv(envs.ModuleEvalEnv):
    """Env over the module that outputs its input and carries it as its discrete state"""

    module: InputEcho

    @staticmethod
    def create_state(observations, inputs):
        return InputEcho.State(previous_input=observations["previous_input"])

    @staticmethod
    def create_inputs(inputs):
        return InputEcho.Inputs(u=inputs["u"])


class CallCounterEnv(envs.ModuleEvalEnv):
    """Env over the module that outputs how many calls advanced its state"""

    module: CallCounter

    @staticmethod
    def create_state(observations, inputs):
        return CallCounter.State(count=observations["count"])

    @staticmethod
    def create_inputs(inputs):
        return CallCounter.Inputs(u=inputs["u"])


DIFFRAX_STEPPERS = (StepperType.DIFFRAX_EULER, StepperType.DIFFRAX_TSIT5, StepperType.DIFFRAX_DOPRI5)


def _trapezoid_integral(time: np.ndarray, input_samples: np.ndarray, state_initial: float) -> np.ndarray:
    """State of dx/dt = u for the input interpolated linearly between its samples"""
    input_step_means = (input_samples[:-1] + input_samples[1:]) / 2
    state_increments = np.diff(time) * input_step_means
    state_after_start = state_initial + np.cumsum(state_increments)
    return np.concatenate([[state_initial], state_after_start])


class TestEnvInputAlignment:
    """Check that the module call at time[i] of an env rollout receives the input sample i, the path every training run takes"""

    @pytest.mark.parametrize(
        "stepper",
        [
            StepperType.SIMPLE_EULER,
            StepperType.DISCRETE,
            StepperType.DIFFRAX_EULER,
            StepperType.DIFFRAX_TSIT5,
            StepperType.DIFFRAX_DOPRI5,
        ],
    )
    def test_env_step_receives_input_sample_of_its_time(self, stepper):
        """Saved inputs and outputs of every stepper are the samples of the save times.

        The simple Euler and discrete steppers save the module call of each step.
        A diffrax stepper saves a module call of its own at every save time, apart from the calls of the solver,
        so for it this checks the input path at the sample times, and the state tests check what the solver integrated.
        """
        time, input_samples = alignment_time_and_input(uniform_time=stepper in DIFFRAX_STEPPERS)
        env = InputIntegratorEnv(module=InputIntegrator(), stepper=stepper)
        env_input = envs.ModuleEvalEnvInput(
            initial_state={"x": jnp.asarray(0.5)}, inputs={"u": jnp.asarray(input_samples)}, time=jnp.asarray(time)
        )
        sol = env(env_input)
        input_seen = np.asarray(sol.ys["output"].u_seen)
        input_saved = np.asarray(sol.ys["inputs"].u)
        if stepper in DIFFRAX_STEPPERS:
            # A linear path reaches the sample at its time up to the rounding of the interpolation
            np.testing.assert_allclose(input_seen, input_samples, rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(input_saved, input_samples, rtol=1e-12, atol=1e-12)
        else:
            np.testing.assert_array_equal(input_seen, input_samples)
            np.testing.assert_array_equal(input_saved, input_samples)

    @pytest.mark.parametrize("stepper", [StepperType.SIMPLE_EULER, StepperType.DIFFRAX_EULER])
    def test_env_integrator_matches_forward_euler_sum(self, stepper, output_dir):
        """x[n] = x[0] + sum over i < n of (time[i+1] - time[i]) u[i], the sum a one-sample shift of the input changes"""
        is_diffrax = stepper in DIFFRAX_STEPPERS
        time, input_samples = alignment_time_and_input(uniform_time=is_diffrax)
        state_initial = 0.5
        env = InputIntegratorEnv(module=InputIntegrator(), stepper=stepper)
        env_input = envs.ModuleEvalEnvInput(
            initial_state={"x": jnp.asarray(state_initial)}, inputs={"u": jnp.asarray(input_samples)}, time=jnp.asarray(time)
        )
        sol = env(env_input)
        state = np.asarray(sol.ys["state"].x)
        input_seen = np.asarray(sol.ys["output"].u_seen)
        state_expected = forward_euler_sum(time, input_samples, state_initial)
        np.testing.assert_allclose(state, state_expected, rtol=1e-10, atol=1e-10)

        # The state an input one sample late leads to is far from it, so the comparison above tells the two apart
        input_one_sample_late = np.concatenate([input_samples[:1], input_samples[:-1]])
        state_input_late = forward_euler_sum(time, input_one_sample_late, state_initial)
        assert np.max(np.abs(state_input_late - state_expected)) > 0.1

        fig = input_alignment_figure(
            time,
            input_samples,
            input_seen,
            title=f"env, {stepper.name}: integrator dx/dt = u",
            input_held=not is_diffrax,
            state=state,
            state_expected=state_expected,
            state_expected_label="forward Euler sum of the input given",
            state_contrast=state_input_late,
            state_contrast_label="forward Euler sum of the input one sample late",
        )
        save_dark_figure(fig, output_dir / f"integrator_{stepper.name}.png")

    def test_env_discrete_module_echoes_input(self, output_dir):
        """Under the discrete stepper a module that outputs its input returns sample i at time[i]"""
        stepper = StepperType.DISCRETE
        time, input_samples = alignment_time_and_input(uniform_time=False)
        env = InputEchoEnv(module=InputEcho(), stepper=stepper)
        env_input = envs.ModuleEvalEnvInput(
            initial_state={"previous_input": jnp.asarray(-3.0)}, inputs={"u": jnp.asarray(input_samples)}, time=jnp.asarray(time)
        )
        sol = env(env_input)
        echo = np.asarray(sol.ys["output"].echo)
        np.testing.assert_array_equal(echo, input_samples)
        # The echo is not the input of the step before
        assert not np.array_equal(echo[1:], input_samples[:-1])

        fig = input_alignment_figure(time, input_samples, echo, title="env, DISCRETE: module that outputs its input")
        save_dark_figure(fig, output_dir / "echo_DISCRETE.png")

    @pytest.mark.parametrize("stepper", [StepperType.DIFFRAX_TSIT5, StepperType.DIFFRAX_DOPRI5])
    def test_env_runge_kutta_integrates_linear_inputs(self, stepper, output_dir):
        """A Runge-Kutta stepper integrates the input interpolated linearly between its samples, the trapezoid integral"""
        time, input_samples = alignment_time_and_input(uniform_time=True)
        state_initial = 0.5
        env = InputIntegratorEnv(module=InputIntegrator(), stepper=stepper)
        env_input = envs.ModuleEvalEnvInput(
            initial_state={"x": jnp.asarray(state_initial)}, inputs={"u": jnp.asarray(input_samples)}, time=jnp.asarray(time)
        )
        sol = env(env_input)
        state = np.asarray(sol.ys["state"].x)
        input_seen = np.asarray(sol.ys["output"].u_seen)
        state_expected = _trapezoid_integral(time, input_samples, state_initial)
        np.testing.assert_allclose(state, state_expected, rtol=1e-9, atol=1e-9)

        state_euler = forward_euler_sum(time, input_samples, state_initial)
        assert np.max(np.abs(state_euler - state_expected)) > 0.1

        fig = input_alignment_figure(
            time,
            input_samples,
            input_seen,
            title=f"env, {stepper.name}: integrator dx/dt = u",
            input_held=False,
            state=state,
            state_expected=state_expected,
            state_expected_label="trapezoid integral of the input given",
            state_contrast=state_euler,
            state_contrast_label="forward Euler sum of the input given",
        )
        save_dark_figure(fig, output_dir / f"integrator_{stepper.name}.png")

    @pytest.mark.parametrize("stepper", [StepperType.SIMPLE_EULER, StepperType.DIFFRAX_TSIT5])
    def test_env_holds_last_valid_input_over_padded_tail(self, stepper, output_dir):
        """A short sample of a batch is padded with NaN inputs at times one rounding step apart, as a dataloader pads it.

        The rollout keeps the last real input over the padding, and the state stays where the real steps left it.
        """
        num_times = 16
        num_real_short = 9
        num_padded = num_times - num_real_short
        state_initial = 0.5
        rng = np.random.default_rng(3)
        input_samples = rng.normal(size=(2, num_times))
        time_raw = np.tile(np.arange(num_times) * 0.25, (2, 1))
        input_samples[1, num_real_short:] = np.nan
        time_raw[1, num_real_short:] = np.nan
        time_raw_jax = jnp.asarray(time_raw)
        time_padded = jax.vmap(pad_time_with_epsilon)(time_raw_jax)
        time = np.asarray(time_padded)
        assert np.all(np.diff(time, axis=1) > 0)

        env = InputIntegratorEnv(module=InputIntegrator(), stepper=stepper)
        env_input = envs.ModuleEvalEnvInput(
            initial_state={"x": jnp.full(2, state_initial)}, inputs={"u": jnp.asarray(input_samples)}, time=time_padded
        )
        sol = jax.vmap(env)(env_input)
        input_seen = np.asarray(sol.ys["output"].u_seen)
        state = np.asarray(sol.ys["state"].x)

        # The whole sample sees every input, and the short sample its real inputs, then the last of them over the padding
        last_real_input = input_samples[1, num_real_short - 1]
        input_short_expected = np.concatenate([input_samples[1, :num_real_short], np.full(num_padded, last_real_input)])
        inputs_expected = np.stack([input_samples[0], input_short_expected])
        if stepper == StepperType.SIMPLE_EULER:
            np.testing.assert_array_equal(input_seen, inputs_expected)
        else:
            np.testing.assert_allclose(input_seen, inputs_expected, rtol=1e-12, atol=1e-12)

        # The padded steps are too short to move the state
        state_short_padding = state[1, num_real_short - 1 :]
        np.testing.assert_allclose(state_short_padding, state_short_padding[0], rtol=0, atol=1e-12)
        assert np.all(np.isfinite(state))

        states_expected = None
        if stepper == StepperType.SIMPLE_EULER:
            # Forward Euler over the padded times with the inputs received is the whole rollout of both samples
            state_whole_expected = forward_euler_sum(time[0], inputs_expected[0], state_initial)
            state_short_expected = forward_euler_sum(time[1], inputs_expected[1], state_initial)
            states_expected = np.stack([state_whole_expected, state_short_expected])
            np.testing.assert_allclose(state, states_expected, rtol=1e-12, atol=1e-12)

        step_idxs = np.arange(num_times)
        fig, axes = plt.subplots(2, 2, figsize=(15, 8), constrained_layout=True, sharex=True)
        sample_titles = ["whole sample", f"short sample, {num_padded} padded steps"]
        for sample_idx in range(2):
            ax_input = axes[0, sample_idx]
            ax_state = axes[1, sample_idx]
            ax_input.plot(
                step_idxs, input_samples[sample_idx], "o", color=COLOR_GIVEN, markersize=11, label="input given (NaN over the padding)"
            )
            ax_input.plot(step_idxs, input_seen[sample_idx], "o", color=COLOR_RESULT, markersize=5, label="input the module received")
            if states_expected is not None:
                ax_state.plot(
                    step_idxs,
                    states_expected[sample_idx],
                    color=COLOR_REFERENCE,
                    linewidth=5,
                    alpha=0.5,
                    label="forward Euler sum over the padded times",
                )
            ax_state.plot(step_idxs, state[sample_idx], "o-", color=COLOR_RESULT, markersize=4, linewidth=1, label="state of the rollout")
            if sample_idx == 1:
                for ax in (ax_input, ax_state):
                    ax.axvspan(num_real_short - 0.5, num_times - 0.5, color=COLOR_GIVEN, alpha=0.12, label="padded steps")
            ax_input.set_title(sample_titles[sample_idx])
            ax_input.set_ylabel("input")
            ax_state.set_ylabel("state")
            ax_state.set_xlabel("step index")
            ax_input.legend()
            ax_state.legend()
        fig.suptitle(f"env, {stepper.name}: batch of a whole sample and a short sample padded at the end")
        save_dark_figure(fig, output_dir / f"padded_tail_{stepper.name}.png")

    @pytest.mark.parametrize("time_dtype", [np.float32, np.float64])
    @pytest.mark.parametrize("stepper", [StepperType.SIMPLE_EULER, StepperType.DISCRETE])
    def test_env_step_receives_input_sample_on_float32_and_float64_timebases(self, stepper, time_dtype):
        """Check that no rounding moves a step off its sample on a float32 or a float64 time base.

        The steppers that step on the time base evaluate the inputs at the values of the time base itself.
        The time base starts at 1000 s on a 1 ms step, where float32 keeps only about 16 values per step.
        """
        num_times = 500
        rng = np.random.default_rng(5)
        input_samples = rng.normal(size=num_times).astype(time_dtype)
        time = time_dtype(1000.0) + np.arange(num_times, dtype=time_dtype) * time_dtype(1e-3)
        assert time.dtype == time_dtype
        assert np.all(np.diff(time) > 0)
        env = InputIntegratorEnv(module=InputIntegrator(), stepper=stepper)
        env_input = envs.ModuleEvalEnvInput(
            initial_state={"x": jnp.asarray(0.5, dtype=time_dtype)}, inputs={"u": jnp.asarray(input_samples)}, time=jnp.asarray(time)
        )
        assert env_input.time.dtype == time_dtype
        sol = env(env_input)
        input_seen = np.asarray(sol.ys["output"].u_seen)
        input_saved = np.asarray(sol.ys["inputs"].u)
        np.testing.assert_array_equal(input_seen, input_samples)
        np.testing.assert_array_equal(input_saved, input_samples)

    def test_env_discrete_module_echoes_last_valid_input_over_padded_tail(self):
        """Under the discrete stepper the padded steps of a short sample receive its last real input"""
        num_times = 12
        num_real = 7
        num_padded = num_times - num_real
        rng = np.random.default_rng(4)
        input_real = rng.normal(size=num_real)
        input_samples = np.concatenate([input_real, np.full(num_padded, np.nan)])
        time_real = np.arange(num_real) * 1e-3
        time_raw = np.concatenate([time_real, np.full(num_padded, np.nan)])
        time_raw_jax = jnp.asarray(time_raw)
        time_padded = pad_time_with_epsilon(time_raw_jax)
        env = InputEchoEnv(module=InputEcho(), stepper=StepperType.DISCRETE)
        env_input = envs.ModuleEvalEnvInput(
            initial_state={"previous_input": jnp.asarray(-3.0)}, inputs={"u": jnp.asarray(input_samples)}, time=time_padded
        )
        sol = env(env_input)
        echo = np.asarray(sol.ys["output"].echo)
        echo_expected = np.concatenate([input_real, np.full(num_padded, input_real[-1])])
        np.testing.assert_array_equal(echo, echo_expected)

    @pytest.mark.parametrize("stepper", [StepperType.SIMPLE_EULER, StepperType.DISCRETE])
    def test_env_holds_discrete_state_over_padded_tail(self, stepper, output_dir):
        """Check that the steppers that step on the time base advance the state once per real step, and never over the padding.

        The module counts the calls that advanced its state.
        A whole sample counts every step, and a short sample stops at its last real time and repeats that output over the padding.
        """
        num_times = 16
        num_real_short = 9
        num_padded = num_times - num_real_short
        time_one_sample = np.arange(num_times) * 1e-3
        time_raw = np.tile(time_one_sample, (2, 1))
        input_samples = np.ones((2, num_times))
        time_raw[1, num_real_short:] = np.nan
        input_samples[1, num_real_short:] = np.nan
        time_raw_jax = jnp.asarray(time_raw)
        time_padded = jax.vmap(pad_time_with_epsilon)(time_raw_jax)

        env = CallCounterEnv(module=CallCounter(), stepper=stepper)
        env_input = envs.ModuleEvalEnvInput(
            initial_state={"count": jnp.zeros(2, dtype=int)}, inputs={"u": jnp.asarray(input_samples)}, time=time_padded
        )
        sol = jax.vmap(env)(env_input)
        count = np.asarray(sol.ys["output"].count)

        step_idxs = np.arange(num_times)
        count_short_expected = np.minimum(step_idxs, num_real_short - 1)
        count_expected = np.stack([step_idxs, count_short_expected])
        count_stepped_over_padding = np.stack([step_idxs, step_idxs])

        fig, axes = plt.subplots(1, 2, figsize=(15, 5), constrained_layout=True, sharey=True)
        sample_titles = ["whole sample", f"short sample, {num_padded} padded steps"]
        for sample_idx, ax in enumerate(axes):
            ax.plot(
                step_idxs,
                count_stepped_over_padding[sample_idx],
                color=COLOR_GIVEN,
                linewidth=1,
                linestyle="--",
                label="count if every call advanced the state",
            )
            ax.plot(
                step_idxs, count_expected[sample_idx], color=COLOR_REFERENCE, linewidth=5, alpha=0.5, label="real steps before each time"
            )
            ax.plot(step_idxs, count[sample_idx], "o", color=COLOR_RESULT, markersize=5, label="count the module reported")
            if sample_idx == 1:
                ax.axvspan(num_real_short - 0.5, num_times - 0.5, color=COLOR_GIVEN, alpha=0.12, label="padded steps")
            ax.set_title(sample_titles[sample_idx])
            ax.set_xlabel("step index")
            ax.legend()
        axes[0].set_ylabel("calls that advanced the state")
        fig.suptitle(f"env, {stepper.name}: the state is held over the padded steps of a short sample")
        save_dark_figure(fig, output_dir / f"held_state_{stepper.name}.png")

        np.testing.assert_array_equal(count, count_expected)

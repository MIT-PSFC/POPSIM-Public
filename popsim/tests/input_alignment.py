"""Inputs, references, the env, and the figure shared by the tests of which input sample a rollout step receives"""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from popsim.ml.envs import ModuleEvalEnv
from popsim.modules.module_examples import InputIntegrator
from popsim.tests.figures import COLOR_GIVEN, COLOR_REFERENCE, COLOR_RESULT, COLOR_WRONG


class InputIntegratorEnv(ModuleEvalEnv):
    """Env over the integrator dx/dt = u, which reports the input every call received"""

    module: InputIntegrator

    @staticmethod
    def create_state(observations, inputs):
        return InputIntegrator.State(x=observations["x"])

    @staticmethod
    def create_inputs(inputs):
        return InputIntegrator.Inputs(u=inputs["u"])


def alignment_time_and_input(uniform_time: bool) -> tuple[np.ndarray, np.ndarray]:
    """Time base and input samples of the input alignment tests.

    The samples are random, so a rollout fed any other sample than that of its step is told apart.
    The steppers that step on the time base itself take the random time steps.
    A diffrax solver builds its time grid from one step size, so it takes the uniform time base:
    with a step floats hold exactly it takes one step per sample interval,
    and each step ends within a rounding error of a sample time.
    """
    num_times = 24
    rng = np.random.default_rng(7)
    input_samples = rng.normal(size=num_times)
    if uniform_time:
        time = np.arange(num_times) * 0.25
    else:
        time_steps = rng.uniform(0.05, 0.3, size=num_times - 1)
        time_after_start = np.cumsum(time_steps)
        time = np.concatenate([[0.0], time_after_start])
    return time, input_samples


def forward_euler_sum(time: np.ndarray, input_samples: np.ndarray, state_initial: float) -> np.ndarray:
    """State of dx/dt = u under forward Euler, where the step that starts at time[i] uses the input sample i"""
    state_increments = np.diff(time) * input_samples[:-1]
    state_after_start = state_initial + np.cumsum(state_increments)
    return np.concatenate([[state_initial], state_after_start])


def input_alignment_figure(
    time: np.ndarray,
    input_given: np.ndarray,
    input_seen: np.ndarray,
    title: str,
    input_held: bool = True,
    state: np.ndarray | None = None,
    state_expected: np.ndarray | None = None,
    state_expected_label: str = "",
    state_contrast: np.ndarray | None = None,
    state_contrast_label: str = "",
) -> Figure:
    """Figure of the input a module received at every step against the input it was given, over the state it led to.

    The input one sample late is drawn beside them, the picture of a module fed the sample of the step before.
    The input given is drawn as the path the rollout evaluates:
    held from each sample to the next when input_held, else linear between the samples.
    The state panel is left out without a state.
    """
    num_rows = 1 if state is None else 2
    fig, axes = plt.subplots(num_rows, 1, figsize=(11, 4.5 * num_rows), constrained_layout=True, sharex=True, squeeze=False)
    input_one_sample_late = np.concatenate([input_given[:1], input_given[:-1]])
    ax_input = axes[0, 0]
    if input_held:
        ax_input.step(
            time, input_given, where="post", color=COLOR_GIVEN, linewidth=5, alpha=0.5, label="input given, held to the next sample"
        )
    else:
        ax_input.plot(time, input_given, color=COLOR_GIVEN, linewidth=5, alpha=0.5, label="input given, linear between the samples")
    ax_input.plot(time, input_one_sample_late, "x", color=COLOR_WRONG, markersize=8, label="input one sample late")
    ax_input.plot(time, input_seen, "o", color=COLOR_RESULT, markersize=6, label="input the module received")
    ax_input.set_ylabel("input")
    ax_input.set_title(title)
    ax_input.legend()
    if state is not None:
        ax_state = axes[1, 0]
        if state_contrast is not None:
            ax_state.plot(time, state_contrast, "--", color=COLOR_WRONG, linewidth=1.5, label=state_contrast_label)
        if state_expected is not None:
            ax_state.plot(time, state_expected, color=COLOR_REFERENCE, linewidth=5, alpha=0.5, label=state_expected_label)
        ax_state.plot(time, state, "o-", color=COLOR_RESULT, markersize=4, linewidth=1, label="state of the rollout")
        ax_state.set_ylabel("state")
        ax_state.legend()
    axes[-1, 0].set_xlabel("time")
    return fig

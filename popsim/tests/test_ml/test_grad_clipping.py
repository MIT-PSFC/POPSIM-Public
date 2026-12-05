import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import optax

from popsim.ml.grad_clipping import ClipByRunningNormState, clip_by_running_norm
from popsim.tests.figures import COLOR_GIVEN, COLOR_REFERENCE, COLOR_RESULT, COLOR_WRONG, save_dark_figure

WINDOW_STEPS = 50
MAX_RATIO = 10.0
MIN_NORMS = 10

# Direction of every test gradient, over two leaves: the squares sum to 1
DIRECTION_WEIGHT = jnp.asarray([[0.5, -0.5], [0.5, 0.3]])
DIRECTION_BIAS = jnp.asarray([0.4, 0.0])

# Tolerance and largest value of the default float, 64-bit unless JAX_ENABLE_X64 turns it off
FLOAT_INFO = jnp.finfo(DIRECTION_WEIGHT.dtype)
RTOL = 1000 * float(FLOAT_INFO.eps)
FLOAT_MAX = float(FLOAT_INFO.max)


def _gradient_with_norm(norm: float) -> dict:
    """Gradient tree of a given global norm along the test direction"""
    return {"weight": norm * DIRECTION_WEIGHT, "bias": norm * DIRECTION_BIAS}


def _clip_gradients(norms: np.ndarray) -> tuple[np.ndarray, np.ndarray, ClipByRunningNormState]:
    """Run gradients of the given global norms through one clip_by_running_norm.

    Returns the global norm of every clipped gradient, the clip scale of every step, and the final state.
    """
    grad_clip = clip_by_running_norm(WINDOW_STEPS, MAX_RATIO, MIN_NORMS)
    update = jax.jit(grad_clip.update)
    state = grad_clip.init(_gradient_with_norm(1.0))
    norms_clipped = []
    clip_scales = []
    for norm in norms:
        gradient = _gradient_with_norm(norm)
        gradient_clipped, state = update(gradient, state)
        norm_clipped = optax.tree.norm(gradient_clipped)
        norms_clipped.append(norm_clipped)
        clip_scales.append(state.clip_scale)
    norms_clipped_array = np.asarray(norms_clipped)
    clip_scales_array = np.asarray(clip_scales)
    return norms_clipped_array, clip_scales_array, state


def test_in_range_gradients_returned_exactly():
    """Gradients within max_ratio of the window median come back bit for bit, before and after the window fills"""
    grad_clip = clip_by_running_norm(WINDOW_STEPS, MAX_RATIO, MIN_NORMS)
    update = jax.jit(grad_clip.update)
    state = grad_clip.init(_gradient_with_norm(1.0))
    rng = np.random.default_rng(0)
    # Within a factor 3 of each other, so no norm passes 10 times the median
    norms = rng.uniform(1.0, 3.0, size=3 * WINDOW_STEPS)
    for norm in norms:
        gradient = _gradient_with_norm(norm)
        gradient_clipped, state = update(gradient, state)
        np.testing.assert_array_equal(gradient_clipped["weight"], gradient["weight"])
        np.testing.assert_array_equal(gradient_clipped["bias"], gradient["bias"])
        assert state.clip_scale == 1.0


def test_outlier_rescaled_to_limit_with_direction_kept():
    grad_clip = clip_by_running_norm(WINDOW_STEPS, MAX_RATIO, MIN_NORMS)
    gradient_typical = _gradient_with_norm(2.0)
    state = grad_clip.init(gradient_typical)
    for _ in range(WINDOW_STEPS):
        _, state = grad_clip.update(gradient_typical, state)

    gradient_outlier = _gradient_with_norm(2000.0)
    gradient_clipped, state = grad_clip.update(gradient_outlier, state)

    # The window median is 2, so the limit is 20
    norm_clipped = optax.tree.norm(gradient_clipped)
    np.testing.assert_allclose(norm_clipped, 20.0, rtol=RTOL)
    np.testing.assert_allclose(state.clip_scale, 0.01, rtol=RTOL)
    np.testing.assert_allclose(gradient_clipped["weight"], 20.0 * DIRECTION_WEIGHT, rtol=RTOL)
    np.testing.assert_allclose(gradient_clipped["bias"], 20.0 * DIRECTION_BIAS, rtol=RTOL, atol=0.0)


def test_clipped_leaves_keep_dtype():
    """A float32 leaf beside a leaf of the default float stays float32 through a clipped step"""
    grad_clip = clip_by_running_norm(WINDOW_STEPS, MAX_RATIO, MIN_NORMS)
    weight_float32 = DIRECTION_WEIGHT.astype(jnp.float32)
    gradient_typical = {"weight": weight_float32, "bias": DIRECTION_BIAS}
    gradient_outlier = {"weight": 1000.0 * weight_float32, "bias": 1000.0 * DIRECTION_BIAS}
    update = jax.jit(grad_clip.update)
    state = grad_clip.init(gradient_typical)
    for _ in range(WINDOW_STEPS):
        _, state = update(gradient_typical, state)
    gradient_clipped, state_clipped = update(gradient_outlier, state)

    assert state_clipped.clip_scale < 1.0
    assert gradient_clipped["weight"].dtype == jnp.float32
    assert gradient_clipped["bias"].dtype == DIRECTION_BIAS.dtype
    assert state_clipped.norm_window.dtype == state.norm_window.dtype
    assert state_clipped.clip_scale.dtype == state.clip_scale.dtype


def test_no_clip_until_min_norms_recorded():
    """An outlier among the first min_norms gradients passes, the same outlier one step later is clipped.

    The limit of that step is max_ratio times the median of the min_norms recorded norms alone:
    counting the empty slots of the window as 0 would give a median of 0 and clip nothing.
    """
    norms = np.ones(MIN_NORMS + 1)
    norms[MIN_NORMS - 1] = 1e6
    norms[MIN_NORMS] = 1e6
    norms_clipped, clip_scales, _ = _clip_gradients(norms)
    np.testing.assert_allclose(norms_clipped[MIN_NORMS - 1], 1e6, rtol=RTOL)
    assert clip_scales[MIN_NORMS - 1] == 1.0
    np.testing.assert_allclose(norms_clipped[MIN_NORMS], MAX_RATIO, rtol=RTOL)


def test_sustained_rise_releases_after_half_window():
    """A norm that rises 100 times and stays is clipped only until half the window holds the new norm"""
    norms_before = np.ones(WINDOW_STEPS)
    norms_after = np.full(2 * WINDOW_STEPS, 100.0)
    norms = np.concatenate([norms_before, norms_after])
    _, clip_scales, _ = _clip_gradients(norms)
    is_clipped_after = clip_scales[WINDOW_STEPS:] < 1.0
    num_clipped_expected = WINDOW_STEPS // 2
    assert is_clipped_after[:num_clipped_expected].all()
    assert not is_clipped_after[num_clipped_expected:].any()


def test_zero_median_window_never_clips():
    """After a window of zero gradients the nonzero ones pass, a limit of 0 would zero them for half a window"""
    norms_zero = np.zeros(WINDOW_STEPS)
    norms_finite = np.full(WINDOW_STEPS // 2 - 1, 3.0)
    norms = np.concatenate([norms_zero, norms_finite])
    norms_clipped, clip_scales, _ = _clip_gradients(norms)
    np.testing.assert_allclose(norms_clipped[WINDOW_STEPS:], norms_finite, rtol=RTOL)
    np.testing.assert_array_equal(clip_scales, 1.0)


def test_non_finite_norm_not_recorded():
    """A NaN norm passes its gradient unchanged, an infinite norm multiplies it by 0, and neither changes the window"""
    grad_clip = clip_by_running_norm(WINDOW_STEPS, MAX_RATIO, MIN_NORMS)
    gradient_typical = _gradient_with_norm(1.0)
    state_full = grad_clip.init(gradient_typical)
    for _ in range(WINDOW_STEPS):
        _, state_full = grad_clip.update(gradient_typical, state_full)

    gradient_nan = {"weight": jnp.nan * DIRECTION_WEIGHT, "bias": DIRECTION_BIAS}
    gradient_nan_out, state_after_nan = grad_clip.update(gradient_nan, state_full)
    assert np.isnan(gradient_nan_out["weight"]).all()
    np.testing.assert_array_equal(gradient_nan_out["bias"], DIRECTION_BIAS)
    np.testing.assert_array_equal(state_after_nan.norm_window, state_full.norm_window)
    assert state_after_nan.num_norms_recorded == state_full.num_norms_recorded

    # The squares of finite entries overflow, so the norm is infinite while every entry is finite
    norm_overflow = FLOAT_MAX**0.75
    gradient_overflow = _gradient_with_norm(norm_overflow)
    assert np.isfinite(gradient_overflow["weight"]).all()
    gradient_overflow_out, state_after_overflow = grad_clip.update(gradient_overflow, state_full)
    np.testing.assert_array_equal(gradient_overflow_out["weight"], 0.0)
    np.testing.assert_array_equal(state_after_overflow.norm_window, state_full.norm_window)
    assert state_after_overflow.num_norms_recorded == state_full.num_norms_recorded

    # An infinite entry times 0 is NaN, which is left for the caller to reject
    weight_inf_entry = DIRECTION_WEIGHT.at[0, 0].set(jnp.inf)
    gradient_inf = {"weight": weight_inf_entry, "bias": DIRECTION_BIAS}
    gradient_inf_out, state_after_inf = grad_clip.update(gradient_inf, state_full)
    assert np.isnan(gradient_inf_out["weight"][0, 0])
    np.testing.assert_array_equal(gradient_inf_out["bias"], 0.0)
    np.testing.assert_array_equal(state_after_inf.norm_window, state_full.norm_window)
    assert state_after_inf.num_norms_recorded == state_full.num_norms_recorded


def test_heavy_tailed_norms_clip_only_spikes(output_dir):
    """Clip a drifting log-normal norm sequence with planted spikes.

    The typical norm falls 100 times and rises 10 times again, as over a training run.
    Every planted spike after min_norms recorded norms is rescaled onto the limit.
    The spike before them and every other step pass unchanged.
    """
    num_steps = 2000
    rng = np.random.default_rng(1)
    steps = np.arange(num_steps)
    # Typical norm: from 1 down to 0.01 at step 1200, then up to 0.1 at the end
    log10_norm_typical = np.interp(steps, [0, 1200, num_steps - 1], [0.0, -2.0, -1.0])
    norm_typical = 10.0**log10_norm_typical
    norm_noise = rng.lognormal(mean=0.0, sigma=0.4, size=num_steps)
    norms = norm_typical * norm_noise
    spike_steps = np.asarray([4, 30, 120, 400, 401, 402, 900, 1300, 1750])
    spike_ratios = np.asarray([1e3, 1e4, 1e3, 1e5, 1e5, 1e5, 30.0, 1e2, 1e6])
    norms[spike_steps] = norm_typical[spike_steps] * spike_ratios

    norms_clipped, clip_scales, _ = _clip_gradients(norms)

    # Limit of every step, from the window of raw norms before it
    norm_limits = np.full(num_steps, np.inf)
    for step in range(MIN_NORMS, num_steps):
        window_start = max(step - WINDOW_STEPS, 0)
        norm_window = norms[window_start:step]
        norm_median = np.median(norm_window)
        norm_limits[step] = MAX_RATIO * norm_median

    is_spike = np.zeros(num_steps, dtype=bool)
    is_spike[spike_steps] = True
    is_guarded = steps >= MIN_NORMS
    is_spike_guarded = is_spike & is_guarded
    is_spike_unguarded = is_spike & ~is_guarded
    is_clipped = clip_scales < 1.0
    num_clipped = int(is_clipped.sum())
    np.testing.assert_array_equal(is_clipped, is_spike_guarded)
    np.testing.assert_allclose(norms_clipped[~is_clipped], norms[~is_clipped], rtol=RTOL)
    np.testing.assert_allclose(norms_clipped[is_clipped], norm_limits[is_clipped], rtol=RTOL)

    fig, (ax_norm, ax_scale) = plt.subplots(2, 1, figsize=(11, 7), sharex=True, height_ratios=[3, 1])
    ax_norm.semilogy(steps, norms, color=COLOR_GIVEN, lw=0.8, label="global norm before the clip")
    ax_norm.semilogy(steps, norm_limits, color=COLOR_REFERENCE, lw=1.2, label=f"limit, {MAX_RATIO:g} x median of the last {WINDOW_STEPS}")
    ax_norm.semilogy(steps, norms_clipped, color=COLOR_RESULT, lw=0.8, label="global norm after the clip")
    ax_norm.semilogy(
        steps[is_spike_unguarded], norms[is_spike_unguarded], "o", color=COLOR_WRONG, label=f"spike before {MIN_NORMS} norms are recorded"
    )
    ax_norm.set_ylabel("gradient global norm")
    ax_norm.legend(loc="lower left", fontsize=8)
    ax_scale.semilogy(steps, clip_scales, color=COLOR_RESULT, lw=0.8)
    ax_scale.set_ylabel("clip scale")
    ax_scale.set_xlabel("step")
    fig.suptitle(f"clip_by_running_norm: {num_clipped} of {num_steps} steps clipped")
    save_dark_figure(fig, output_dir / "heavy_tailed_norms.png")

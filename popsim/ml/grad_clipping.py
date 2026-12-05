"""Gradient clipping against the recent gradient norms of a run"""

from typing import NamedTuple

import jax
import jax.numpy as jnp
import optax
from jaxtyping import Array


class ClipByRunningNormState(NamedTuple):
    """State of clip_by_running_norm

    norm_window: global norms of the last window_steps recorded gradients before clipping, 0 where none is stored yet
    num_norms_recorded: number of gradient norms recorded
    clip_scale: factor the last gradient was multiplied by, 1 where it passed unchanged
    """

    norm_window: Array
    num_norms_recorded: Array
    clip_scale: Array


def clip_by_running_norm(window_steps: int = 50, max_ratio: float = 10.0, min_norms: int = 10) -> optax.GradientTransformation:
    """Build a transformation that rescales a gradient whose global norm is an outlier of the recent norms.

    The limit is max_ratio times the median global norm of the last window_steps gradients,
    or of the gradients recorded so far while they are fewer.
    A gradient above the limit is rescaled onto it with its direction kept, every other gradient passes unchanged.
    The limit follows the gradient scale of the run, so it means the same for any loss scale, model size, and batch size.

    Nothing is clipped until min_norms norms are recorded.
    The window records the norms before clipping, so after a lasting rise of the norm the limit catches up within half a window.
    A window whose median is 0 clips nothing,
    since its limit of 0 would zero every gradient until half the window holds nonzero norms.
    A gradient with a NaN norm passes unchanged.
    One with an infinite norm is multiplied by 0 once min_norms norms are recorded,
    so its finite entries become 0 and its infinite ones NaN.
    Neither norm is recorded, so the state stays finite.

    Args:
        window_steps: Number of recent gradient norms the median is taken over
        max_ratio: Largest global norm let through, as a multiple of that median
        min_norms: Number of recorded gradient norms from which gradients are clipped, at most window_steps

    """
    if window_steps < 1:
        raise ValueError(f"window_steps must be at least 1, got {window_steps}")
    if not 1 <= min_norms <= window_steps:
        raise ValueError(f"min_norms must be between 1 and window_steps {window_steps}, got {min_norms}")
    if max_ratio <= 1:
        raise ValueError(f"max_ratio must be above 1, at or below it at least half of all gradients are clipped, got {max_ratio}")

    def _init_fn(params: optax.Params) -> ClipByRunningNormState:
        del params
        norm_window = jnp.zeros(window_steps)
        num_norms_recorded = jnp.zeros((), dtype=jnp.int32)
        clip_scale = jnp.ones(())
        return ClipByRunningNormState(norm_window, num_norms_recorded, clip_scale)

    def _update_fn(
        updates: optax.Updates, state: ClipByRunningNormState, params: optax.Params | None = None
    ) -> tuple[optax.Updates, ClipByRunningNormState]:
        del params
        grad_norm = optax.tree.norm(updates)
        # Until the window is full the recorded norms are its first num_norms_recorded slots.
        # Empty slots sort last as +inf, so the two middle recorded norms sit at the front of the sort.
        window_slots = jnp.arange(window_steps)
        slot_is_recorded = window_slots < state.num_norms_recorded
        norms_recorded = jnp.where(slot_is_recorded, state.norm_window, jnp.inf)
        norms_sorted = jnp.sort(norms_recorded)
        num_norms_held = jnp.minimum(state.num_norms_recorded, window_steps)
        last_held_idx = jnp.maximum(num_norms_held - 1, 0)
        median_idx_low = last_held_idx // 2
        median_idx_high = num_norms_held // 2
        norm_median = 0.5 * norms_sorted[median_idx_low] + 0.5 * norms_sorted[median_idx_high]
        norm_limit = max_ratio * norm_median
        enough_norms = state.num_norms_recorded >= min_norms
        # A NaN norm compares False, so it is never an outlier
        is_outlier = enough_norms & (norm_median > 0) & (grad_norm > norm_limit)
        # The scale of an in-range gradient is 1, so its norm, which may be 0, must not divide
        grad_norm_divisor = jnp.where(is_outlier, grad_norm, 1.0)
        clip_scale_outlier = norm_limit / grad_norm_divisor
        clip_scale_step = jnp.where(is_outlier, clip_scale_outlier, 1.0)
        clip_scale = clip_scale_step.astype(state.clip_scale.dtype)

        def _scale_leaf(leaf: Array) -> Array:
            leaf_scale = clip_scale.astype(leaf.dtype)
            return leaf * leaf_scale

        updates_clipped = jax.tree.map(_scale_leaf, updates)

        norm_is_finite = jnp.isfinite(grad_norm)
        window_write_idx = state.num_norms_recorded % window_steps
        norm_window_written = state.norm_window.at[window_write_idx].set(grad_norm)
        norm_window = jnp.where(norm_is_finite, norm_window_written, state.norm_window)
        num_norms_added = norm_is_finite.astype(jnp.int32)
        num_norms_recorded = state.num_norms_recorded + num_norms_added
        new_state = ClipByRunningNormState(norm_window, num_norms_recorded, clip_scale)
        return updates_clipped, new_state

    return optax.GradientTransformation(_init_fn, _update_fn)

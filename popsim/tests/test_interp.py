import chex
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import pytest

from popsim import interp
from popsim.ml.utils import pad_time_with_epsilon
from popsim.tests.figures import COLOR_GIVEN, COLOR_REFERENCE, COLOR_RESULT, COLOR_WRONG, save_dark_figure


@pytest.mark.parametrize("interp_type", [interp.InterpType.LINEAR, interp.InterpType.CUBIC, interp.InterpType.ZERO_ORDER_HOLD])
def test_linear_interp_time_dic(interp_type):
    tree0 = {
        "a": 1.0,
        "b": {
            "b0": 2.0,
            "b1": [3.0, -3.0],
        }
    }
    tree1 = {
        "a": 2.0,
        "b": {
            "b0": 3.0,
            "b1": [4.0, -4.0],
        }
    }
    tree2 = {
        "a": 3.0,
        "b": {
            "b0": 4.0,
            "b1": [5.0, -5.0],
        }
    }

    interpolated_tree = interp.interp_time_dic({0: tree0, 1: tree1, 2: tree2}, interp_type=interp_type)

    # Time t=0.0.
    expected0 = {
        "a": 1.0,
        "b": {
            "b0": 2.0,
            "b1": [3.0, -3.0],
        }
    }
    chex.assert_trees_all_close(interp.resolve_paths(interpolated_tree, 0.0), expected0)

    # Time t=0.5.
    expected1 = {
        "a": 1.5,
        "b": {
            "b0": 2.5,
            "b1": [3.5, -3.5],
        }
    }

    # In the linear and cubic cases, the interpolated value is the average of the values at t=0 and t=1.
    # In the zero-order hold case, the interpolated value is the value at t=0.
    if interp_type in [interp.InterpType.LINEAR, interp.InterpType.CUBIC]:
        chex.assert_trees_all_close(interp.resolve_paths(interpolated_tree, 0.5), expected1)
    elif interp_type == interp.InterpType.ZERO_ORDER_HOLD:
        chex.assert_trees_all_close(interp.resolve_paths(interpolated_tree, 0.5), expected0)

    # Time t=1.0
    expected2 = {
        "a": 2.0,
        "b": {
            "b0": 3.0,
            "b1": [4.0, -4.0],
        }
    }
    # Every type returns the value of t=1 at t=1 itself
    chex.assert_trees_all_close(interp.resolve_paths(interpolated_tree, 1.0), expected2)

    # Time t=2
    expected3 = {
        "a": 3.0,
        "b": {
            "b0": 4.0,
            "b1": [5.0, -5.0],
        }
    }
    # Every type returns the value of t=2 at t=2 itself
    chex.assert_trees_all_close(interp.resolve_paths(interpolated_tree, 2.0), expected3)


def _last_sample_at_or_before(sample_times: np.ndarray, samples: np.ndarray, query_times: np.ndarray) -> np.ndarray:
    # Simple loop sample and hold for comparison
    # The last sample at or before each time, the first sample before the first time
    held = []
    for query_time in query_times:
        sample_idx = 0
        for candidate_idx, sample_time in enumerate(sample_times):
            if sample_time <= query_time:
                sample_idx = candidate_idx
            elif sample_time > query_time:
                break
        held.append(samples[sample_idx])
    return np.asarray(held)


def _precision_timebases(time_dtype: type, num_samples: int) -> dict[str, np.ndarray]:
    """Strictly increasing timebases of one float precision, each built with a different rounding pattern"""
    rng = np.random.default_rng(1)
    sample_idxs = np.arange(num_samples, dtype=time_dtype)
    step = time_dtype(1e-3)
    steps_uniform = np.full(num_samples, step, dtype=time_dtype)
    steps_random_wide = rng.uniform(1e-4, 1e-2, size=num_samples)
    steps_random = steps_random_wide.astype(time_dtype)
    # The last quarter repeats the last real time, which the dataloader pads to the next representable times
    num_real = 3 * num_samples // 4
    times_repeated = sample_idxs * step
    times_repeated[num_real:] = times_repeated[num_real - 1]
    times_padded = pad_time_with_epsilon(jnp.asarray(times_repeated))
    return {
        "index x 1 ms": sample_idxs * step,
        "linspace": np.linspace(0.0, 2.0, num_samples, dtype=time_dtype),
        "running sum of 1 ms": np.cumsum(steps_uniform, dtype=time_dtype),
        "1000 s + index x 1 ms": time_dtype(1000.0) + sample_idxs * step,
        "running sum of random steps": np.cumsum(steps_random, dtype=time_dtype),
        "epsilon-padded tail": np.asarray(times_padded),
    }


def _values_from_scan(path: interp.ZeroOrderHold, times: jax.Array) -> jax.Array:
    """Values of a path evaluated one time per step of a scan, as the simulation steppers evaluate their inputs"""

    def _step(carry, time):
        return carry, path.evaluate(time)

    _, values = jax.lax.scan(_step, None, times)
    return values


class TestZeroOrderHold:
    def test_holds_each_sample_until_next_sample_time(self, output_dir):
        """Check that the value at a sample time is that sample, held until just below the next sample time"""
        rng = np.random.default_rng(0)
        sample_times = np.array([0.0, 1.0, 1.5, 3.0, 3.25, 5.0])
        num_samples = sample_times.size
        samples = {
            "scalar": rng.normal(size=num_samples),
            "profile": rng.normal(size=(num_samples, 3)),
        }
        path = interp.interp(sample_times, samples, interp.InterpType.ZERO_ORDER_HOLD)
        assert float(path.t0) == sample_times[0]
        assert float(path.t1) == sample_times[-1]

        # At every sample time, the last one included, a scalar time returns that sample
        for sample_idx, sample_time in enumerate(sample_times):
            value_at_sample_time = path.evaluate(sample_time)
            np.testing.assert_array_equal(value_at_sample_time["scalar"], samples["scalar"][sample_idx])
            np.testing.assert_array_equal(value_at_sample_time["profile"], samples["profile"][sample_idx])

        # An array of times returns one value per time
        values_at_sample_times = path.evaluate(sample_times)
        np.testing.assert_array_equal(values_at_sample_times["scalar"], samples["scalar"])
        np.testing.assert_array_equal(values_at_sample_times["profile"], samples["profile"])

        # The closest time below a sample time still returns the sample before
        times_just_below = np.nextafter(sample_times[1:], -np.inf)
        values_just_below = path.evaluate(times_just_below)
        np.testing.assert_array_equal(values_just_below["scalar"], samples["scalar"][:-1])
        np.testing.assert_array_equal(values_just_below["profile"], samples["profile"][:-1])

        # Halfway to the next sample time the earlier sample is held
        times_halfway = (sample_times[:-1] + sample_times[1:]) / 2
        values_halfway = path.evaluate(times_halfway)
        np.testing.assert_array_equal(values_halfway["scalar"], samples["scalar"][:-1])

        # Outside the sample times the first and the last sample are held
        value_before_first = path.evaluate(-1.0)
        value_after_last = path.evaluate(7.0)
        np.testing.assert_array_equal(value_before_first["scalar"], samples["scalar"][0])
        np.testing.assert_array_equal(value_after_last["profile"], samples["profile"][-1])

        # A dense grid of times against the reference loop
        dense_times = np.linspace(-0.5, 5.5, 481)
        dense_values = path.evaluate(dense_times)
        dense_scalar_expected = _last_sample_at_or_before(sample_times, samples["scalar"], dense_times)
        dense_profile_expected = _last_sample_at_or_before(sample_times, samples["profile"], dense_times)
        np.testing.assert_array_equal(dense_values["scalar"], dense_scalar_expected)
        np.testing.assert_array_equal(dense_values["profile"], dense_profile_expected)

        # Two times return the increment between them
        increment = path.evaluate(0.5, 3.1)
        np.testing.assert_array_equal(increment["scalar"], samples["scalar"][3] - samples["scalar"][0])

        fig, ax = plt.subplots(figsize=(10, 5), constrained_layout=True)
        ax.plot(dense_times, dense_values["scalar"], color=COLOR_RESULT, label="path on a dense time grid")
        ax.plot(sample_times, samples["scalar"], "o", color=COLOR_GIVEN, markersize=11, label="samples given")
        ax.plot(sample_times, values_at_sample_times["scalar"], "o", color=COLOR_REFERENCE, markersize=5, label="path at the sample times")
        ax.plot(times_just_below, values_just_below["scalar"], "x", color=COLOR_WRONG, markersize=9, label="path just below a sample time")
        ax.set_xlabel("time")
        ax.set_ylabel("value")
        ax.set_title("Zero-order hold: each sample is held from its time until the next sample time")
        ax.legend()
        save_dark_figure(fig, output_dir / "hold_path.png")

    def test_value_at_sample_time_ignores_left(self):
        """Both sides of a sample time return the sample of that time, the last sample included"""
        rng = np.random.default_rng(0)
        sample_times = np.array([0.0, 0.5, 2.0, 2.5])
        samples = rng.normal(size=sample_times.size)
        path = interp.interp(sample_times, samples, interp.InterpType.ZERO_ORDER_HOLD)
        for left in (True, False):
            values = path.evaluate(sample_times, left=left)
            np.testing.assert_array_equal(values, samples)

    def test_refuses_samples_that_do_not_match_times(self):
        """A leaf without one sample per time would be read past its end, and of two samples at one time only the later is reachable"""
        sample_times = np.array([0.0, 1.0, 2.0, 3.0])
        with pytest.raises(ValueError, match="one sample per time"):
            interp.interp(sample_times, {"short": np.arange(3.0)}, interp.InterpType.ZERO_ORDER_HOLD)
        times_repeated = np.array([0.0, 1.0, 1.0, 3.0])
        with pytest.raises(RuntimeError, match="strictly increasing"):
            interp.interp(times_repeated, np.arange(4.0), interp.InterpType.ZERO_ORDER_HOLD)

    def test_fills_nan_samples_with_last_valid_sample(self, output_dir):
        """A NaN sample holds the last sample of its channel that is not NaN, and a NaN before any sample stays NaN"""
        nan = np.nan
        sample_times = np.arange(7) * 0.5
        samples = np.array(
            [
                [nan, 0.5],
                [1.0, nan],
                [nan, 2.5],
                [nan, 3.5],
                [4.0, nan],
                [5.0, nan],
                [nan, nan],
            ]
        )
        samples_held_expected = np.array(
            [
                [nan, 0.5],
                [1.0, 0.5],
                [1.0, 2.5],
                [1.0, 3.5],
                [4.0, 3.5],
                [5.0, 3.5],
                [5.0, 3.5],
            ]
        )
        path = interp.interp(sample_times, samples, interp.InterpType.ZERO_ORDER_HOLD)
        samples_held = path.evaluate(sample_times)
        np.testing.assert_array_equal(samples_held, samples_held_expected)

        dense_times = np.linspace(0.0, 3.5, 351)
        dense_values_jax = path.evaluate(dense_times)
        dense_values = np.asarray(dense_values_jax)
        fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), constrained_layout=True, sharex=True)
        for channel_idx, ax in enumerate(axes):
            is_missing = np.isnan(samples[:, channel_idx])
            ax.plot(dense_times, dense_values[:, channel_idx], color=COLOR_RESULT, label="path on a dense time grid")
            ax.plot(sample_times, samples[:, channel_idx], "o", color=COLOR_GIVEN, markersize=11, label="samples given")
            ax.plot(
                sample_times[is_missing],
                samples_held[is_missing, channel_idx],
                "x",
                color=COLOR_WRONG,
                markersize=10,
                label="path at the time of a NaN sample",
            )
            ax.set_xlabel("time")
            ax.set_ylabel("value")
            ax.set_title(f"channel {channel_idx}")
            ax.legend()
        fig.suptitle("A NaN sample holds the last valid sample of its channel")
        save_dark_figure(fig, output_dir / "nan_samples.png")

    def test_holds_last_valid_sample_over_epsilon_padded_times(self):
        """A padded tail of a short segment, NaN samples at times one rounding step apart, holds the last real sample"""
        rng = np.random.default_rng(0)
        num_real = 5
        num_padded = 4
        times_raw = np.concatenate([np.arange(num_real) * 1e-3, np.full(num_padded, np.nan)])
        sample_times = pad_time_with_epsilon(jnp.asarray(times_raw))
        assert np.all(np.diff(np.asarray(sample_times)) > 0)
        samples_real = rng.normal(size=num_real)
        samples = np.concatenate([samples_real, np.full(num_padded, np.nan)])
        path = interp.interp(sample_times, samples, interp.InterpType.ZERO_ORDER_HOLD)
        values = path.evaluate(sample_times)
        values_expected = np.concatenate([samples_real, np.full(num_padded, samples_real[-1])])
        np.testing.assert_array_equal(values, values_expected)

    @pytest.mark.parametrize("time_dtype", [np.float32, np.float64])
    def test_sample_times_return_their_sample_in_float32_and_float64(self, time_dtype, output_dir):
        """A time taken from the timebase of the path returns the sample of that time, regardless of float precision.

        Every sample holds its index, so the value returned is the index of the sample that was picked.
        A time rounded to another precision may sit below its sample time, and then returns the sample before.
        """
        num_samples = 2000
        sample_idxs = np.arange(num_samples)
        timebases = _precision_timebases(time_dtype, num_samples)
        other_dtype = np.float64 if time_dtype is np.float32 else np.float32

        fig, axes = plt.subplots(2, 3, figsize=(17, 8), constrained_layout=True, sharex=True)
        for ax, (timebase_name, sample_times) in zip(axes.flat, timebases.items(), strict=True):
            assert sample_times.dtype == time_dtype
            assert np.all(np.diff(sample_times) > 0), timebase_name
            sample_times_jax = jnp.asarray(sample_times)
            assert sample_times_jax.dtype == time_dtype
            path = interp.interp(sample_times_jax, jnp.asarray(sample_idxs), interp.InterpType.ZERO_ORDER_HOLD)

            # The whole timebase at once, one time at a time, and inside a scan as the steppers evaluate it
            picked_array = path.evaluate(sample_times_jax)
            evaluate_each_time = jax.vmap(path.evaluate)
            evaluate_each_time_jit = jax.jit(evaluate_each_time)
            picked_vmap = evaluate_each_time_jit(sample_times_jax)
            picked_scan = _values_from_scan(path, sample_times_jax)
            np.testing.assert_array_equal(picked_array, sample_idxs, err_msg=timebase_name)
            np.testing.assert_array_equal(picked_vmap, sample_idxs, err_msg=timebase_name)
            np.testing.assert_array_equal(picked_scan, sample_idxs, err_msg=timebase_name)

            # The same times rounded to the other precision
            times_other_precision = sample_times.astype(other_dtype)
            times_other_precision_jax = jnp.asarray(times_other_precision)
            picked_other_precision_jax = path.evaluate(times_other_precision_jax)
            picked_other_precision = np.asarray(picked_other_precision_jax)
            if time_dtype is np.float32:
                # float64 holds every float32 value, so nothing moves
                np.testing.assert_array_equal(picked_other_precision, sample_idxs, err_msg=timebase_name)
            else:
                # A float32 time picks the last sample at or before it like any other time,
                # so it picks another sample only where the rounding moved it off its sample time
                times_other_precision_exact = times_other_precision.astype(np.float64)
                picked_expected = _last_sample_at_or_before(sample_times, sample_idxs, times_other_precision_exact)
                np.testing.assert_array_equal(picked_other_precision, picked_expected, err_msg=timebase_name)
                is_other_sample = picked_other_precision != sample_idxs
                assert np.all(times_other_precision_exact[is_other_sample] != sample_times[is_other_sample]), timebase_name
                # Rounded below its sample time, a time picks an earlier sample (the first sample has none before it)
                is_rounded_below = (times_other_precision_exact < sample_times) & (sample_idxs > 0)
                assert np.all(picked_other_precision[is_rounded_below] < sample_idxs[is_rounded_below]), timebase_name

            ax.plot(
                sample_idxs,
                picked_other_precision - sample_idxs,
                ".",
                color=COLOR_WRONG,
                markersize=4,
                label=f"times rounded to {np.dtype(other_dtype).name}",
            )
            ax.plot(sample_idxs, np.asarray(picked_scan) - sample_idxs, color=COLOR_RESULT, label="times of the timebase itself")
            ax.set_title(timebase_name)
            ax.set_xlabel("sample index")
            ax.set_ylabel("picked sample - sample of that time")
            ax.legend()
        fig.suptitle(f"Zero-order hold on {np.dtype(time_dtype).name} timebases: sample picked at each sample time")
        save_dark_figure(fig, output_dir / f"sample_picked_{np.dtype(time_dtype).name}.png")

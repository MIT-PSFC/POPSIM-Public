import jax.numpy as jnp
import numpy as np
import pytest

import popsim.utils as utils
from popsim.ml.utils import pad_time_with_epsilon


@pytest.mark.parametrize(
    "d, parent_key, sep, expected",
    [
        # Test case 1: Simple flat dictionary
        ({"a": 1, "b": 2}, "", ".", {"a": 1, "b": 2}),
        # Test case 2: Nested dictionary
        ({"a": {"b": 2}}, "", ".", {"a.b": 2}),
        # Test case 3: Deeply nested dictionary
        ({"a": {"b": {"c": 3}}}, "", ".", {"a.b.c": 3}),
        # Test case 4: With parent key
        ({"b": 2}, "a", ".", {"a.b": 2}),
        # Test case 5: Mixed types
        ({"a": {"b": 2, "c": [1, 2]}, "d": 4}, "", ".", {"a.b": 2, "a.c": [1, 2], "d": 4}),
        # Test case 6: With different separator
        ({"a": {"b": 2}}, "", "/", {"a/b": 2}),
        # Test case 7: Empty dictionary
        ({}, "", ".", {}),
    ]
)
def test_flatten_dict(d, parent_key, sep, expected):
    result = utils.flatten_dict(d, parent_key=parent_key, sep=sep)
    assert result == expected


@pytest.mark.parametrize("time_dtype", [np.float32, np.float64])
@pytest.mark.parametrize("time_last_real", ["0.1", "one float below 1", "1000"])
def test_steps_advance_time_only_on_real_steps_of_padded_time_base(time_dtype, time_last_real):
    """Check that the real 1 ms steps of a time base advance time, and the steps of the epsilon padding after them do not.

    Below 1 the padding adds the machine epsilon, which is several floats wide at 0.1.
    From one float below 1 the first padded time rounds onto a float of the coarser spacing above 1,
    the widest padding step against time_epsilon of the time it starts at.
    At 1000 the padding adds one float, and float32 holds only about 16 values per real step.
    """
    num_real = 40
    num_padded = 12
    if time_last_real == "one float below 1":
        time_end = np.nextafter(time_dtype(1.0), time_dtype(0.0))
    else:
        time_end = time_dtype(time_last_real)
    steps_before_end = np.arange(num_real - 1, -1, -1, dtype=time_dtype)
    time_real = time_end - steps_before_end * time_dtype(1e-3)
    time_nan = np.full(num_padded, np.nan, dtype=time_dtype)
    time_raw = np.concatenate([time_real, time_nan])
    time_raw_jax = jnp.asarray(time_raw)
    time_padded = pad_time_with_epsilon(time_raw_jax)
    assert time_padded.dtype == time_dtype
    time_steps = np.diff(time_padded)
    assert np.all(time_steps > 0)

    advances = utils.steps_advance_time(time_padded)
    advances_expected = np.arange(num_real + num_padded) < num_real - 1
    np.testing.assert_array_equal(advances, advances_expected)


def test_steps_advance_time_on_integer_time_base():
    """Every positive step of an integer time base advances time, which holds no epsilon padding"""
    time = jnp.array([0, 1, 2, 2, 5])
    advances = utils.steps_advance_time(time)
    np.testing.assert_array_equal(advances, [True, True, False, True, False])

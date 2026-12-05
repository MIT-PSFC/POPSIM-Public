import jax.numpy as jnp
from jaxtyping import ArrayLike


def flatten_dict(d: dict, parent_key: str = "", sep: str = ".") -> dict:
    """Recursively flattens a nested dictionary.

    Args:
        d (dict): The dictionary to flatten.
        parent_key (str, optional): The parent key to prepend. Defaults to "".
        sep (str, optional): The separator. Defaults to ".".

    Returns:
        dict: The flattened dictionary.
    """
    items = {}
    for k, v in d.items():
        new_key = sep.join(filter(None, [parent_key, str(k)]))
        if isinstance(v, dict):
            items.update(flatten_dict(v, new_key, sep=sep))
        else:
            items[new_key] = v
    return items


def time_epsilon(time: ArrayLike) -> ArrayLike:
    """Determine the padding amount to use for time arrays.
    Note this is better than using a fixed epsilon value as it scales the epsilon to the size of the time array.

    Args:
        time (ArrayLike): a single time value or an array of times.

    Returns:
        ArrayLike: the padding amount for each time value.
    """

    minimum_eps = jnp.finfo(time.dtype).eps  # Needed to handle the case where time is 0.0.
    return jnp.maximum(jnp.nextafter(time, jnp.inf) - time, minimum_eps)


def steps_advance_time(time: ArrayLike) -> ArrayLike:
    """Whether the step from each time of a 1D time base to the next advances time, False at the last time.

    A step of a float time base no longer than twice time_epsilon is not a step of the data, wherever it sits:
    a dataloader forward-fills the end of a short segment and advances each padded time by time_epsilon,
    as pad_time_with_epsilon does for a repeated or NaN time.
    Twice, since below 1 the padding adds the machine epsilon, which the next float can round up by half.
    The padding is only recognized in the dtype it was made in, a float32 time base cast to float64 reads as real steps.
    On an integer time base every positive step advances time.
    """
    dts = jnp.diff(time)
    if jnp.issubdtype(time.dtype, jnp.inexact):
        time_epsilons = time_epsilon(time[:-1])
        advances = dts > 2 * time_epsilons
    else:
        advances = dts > 0
    advances_last = jnp.zeros(1, dtype=bool)
    return jnp.concatenate([advances, advances_last])

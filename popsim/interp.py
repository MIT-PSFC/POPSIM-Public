import typing
from enum import IntEnum

import diffrax
import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, ArrayLike, PyTree, ScalarLike

from popsim.array_utils import forward_fill_nans
from popsim.tree_util import tree_transpose


class InterpType(IntEnum):
    LINEAR = 0
    CUBIC = 1
    ZERO_ORDER_HOLD = 2


class ZeroOrderHold(diffrax.AbstractPath):
    """Path that holds each sample from its time until the time of the next sample.

    The value at a sample time is that sample, so the path has one value at every time.
    Before the first sample time the value is the first sample, after the last sample time the last sample.
    NOTE: A time meant to hit a sample must be taken from the timebase ts itself.
    A time computed another way, or rounded to another precision, may sit just below its sample time and return the sample before.

    Attributes:
        ts (Array): times of the samples, in ascending order.
        ys (PyTree[Array]): tree of samples where the first dimension is the same as ts.
    """

    ts: Array
    ys: PyTree[Array]

    def __check_init__(self):
        if self.ts.ndim != 1:
            raise ValueError(f"ts must be one dimensional. Got {self.ts.ndim} dimensions.")
        num_samples = self.ts.shape[0]
        for path, ys_leaf in jax.tree.leaves_with_path(self.ys):
            if ys_leaf.ndim == 0 or ys_leaf.shape[0] != num_samples:
                raise ValueError(
                    f"Every leaf of ys must hold one sample per time, {num_samples} along its first dimension. "
                    f"Got shape {ys_leaf.shape} at {jax.tree_util.keystr(path)}."
                )

    @property
    def t0(self) -> ScalarLike:
        return self.ts[0]

    @property
    def t1(self) -> ScalarLike:
        return self.ts[-1]

    def evaluate(self, t0: ScalarLike | Array, t1: ScalarLike | Array | None = None, left: bool = True) -> PyTree[Array]:
        """Evaluate the held samples.

        Args:
            t0 (ScalarLike | Array): time, or array of times, to evaluate at.
            t1 (ScalarLike | Array | None, optional): if passed, the increment from t0 to t1 is returned instead.
            left (bool, optional): part of the diffrax path interface, ignored since the path has one value at every time.

        Returns:
            PyTree[Array]: the last sample at or before t0, or the increment from t0 to t1.
        """
        if t1 is not None:
            ys_end = self.evaluate(t1)
            ys_start = self.evaluate(t0)
            return jax.tree.map(jnp.subtract, ys_end, ys_start)
        num_samples_at_or_before = jnp.searchsorted(self.ts, t0, side="right")
        sample_idx = jnp.clip(num_samples_at_or_before - 1, 0, self.ts.shape[0] - 1)
        return jax.tree.map(lambda ys_leaf: ys_leaf[sample_idx], self.ys)


def interp(
    times: Array, tree: PyTree[Array], interp_type: InterpType = InterpType.LINEAR
) -> diffrax.LinearInterpolation | diffrax.CubicInterpolation | ZeroOrderHold:
    """Build the path of an interpolation type over data in time.

    Args:
        times (Array): times of the data.
        tree (PyTree[Array]): tree of arrays where the first dimension is the same as times.
        interp_type (InterpType, optional): interpolation interp_type.
            ZERO_ORDER_HOLD forward fills the NaNs of the data, so a missing sample holds the last sample before it.
            It returns every sample in the dtype of its leaf, where the other types return floats.

    Raises:
        ValueError: invalid interp_type, or for ZERO_ORDER_HOLD a leaf without one sample per time.
        RuntimeError: Times that are not strictly increasing.

    Returns:
        diffrax.LinearInterpolation | diffrax.CubicInterpolation | ZeroOrderHold: interpolation object.
    """
    sample_times = jnp.asarray(times)
    sample_times = eqx.error_if(sample_times, sample_times[:-1] >= sample_times[1:], "times must be strictly increasing")

    if interp_type == InterpType.LINEAR:
        return diffrax.LinearInterpolation(ts=sample_times, ys=tree)
    elif interp_type == InterpType.CUBIC:
        return diffrax.CubicInterpolation(ts=sample_times, coeffs=diffrax.backward_hermite_coefficients(sample_times, tree))
    elif interp_type == InterpType.ZERO_ORDER_HOLD:
        tree_filled = jax.tree.map(forward_fill_nans, tree)
        return ZeroOrderHold(ts=sample_times, ys=tree_filled)
    else:
        raise ValueError(f"Unknown interp_type: {interp_type}")


def interp_time_dic(dic_trees: dict[float, PyTree[ArrayLike]], interp_type: InterpType) -> PyTree[diffrax.AbstractPath]:
    """Given a dictionary where keys are times and values are trees, interpolate the trees at the times.

    Args:
        dic_trees (dict[float, PyTree[ArrayLike]]): A dictionary where keys are times and values are trees.
        interp_type (InterpType, optional): interpolation interp_type.

    Raises:
        ValueError: invalid interp_type.

    Returns:
        PyTree[diffrax.AbstractPath]: tree of paths, one per leaf of the trees.
    """
    dic_trees = dict(sorted(dic_trees.items()))  # sort the dictionary by time
    times = jnp.array(list(dic_trees.keys()))
    trees = list(dic_trees.values())
    return interp_tree_seq(times, trees, interp_type)


def interp_tree_seq(times: Array, trees: typing.Sequence[PyTree[ArrayLike]], interp_type: InterpType) -> PyTree[diffrax.AbstractPath]:
    """Given a sequence of times and a list of trees, interpolate the trees at the times.

    Args:
        times (Array): A sequence of times.
        trees (typing.Sequence[dict[float, PyTree[ArrayLike]]]): A list of trees to interpolate.
        interp_type (InterpType, optional): interpolation interp_type.

    Raises:
        ValueError: invalid interp_type.

    Returns:
        PyTree[diffrax.AbstractPath]: tree of paths, one per leaf of the trees.
    """

    def interp_f(arr):
        return interp(times, arr, interp_type)

    trees_transposed = tree_transpose(trees)
    return jax.tree.map(interp_f, trees_transposed)


def resolve_paths(tree: PyTree[ArrayLike | diffrax.AbstractPath], t0: float, *args) -> PyTree[ArrayLike]:
    """Resolve any AbstractPath objects in a PyTree to their values at time t0.

    Args:
        tree (PyTree[Union[ArrayLike, AbstractPath]]): A PyTree of ArrayLike and AbstractPath objects.
        t0 (float): The time at which to evaluate the paths.

    Returns:
        PyTree[ArrayLike]: A PyTree of ArrayLike with all AbstractPath objects resolved to their values at time t0.
    """
    tree_resolved = jax.tree.map(
        lambda leaf: leaf.evaluate(t0, *args) if isinstance(leaf, diffrax.AbstractPath) else leaf,
        tree,
        is_leaf=lambda x: isinstance(x, diffrax.AbstractPath),
    )
    return tree_resolved

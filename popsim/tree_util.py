import collections
import typing
from enum import Enum, IntEnum

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.tree_util as tu
import numpy as np
import orbax.checkpoint as ocp
import xarray as xr
from jaxtyping import Array, ArrayLike, PyTree
from xarray_jax import dims_change_on_unflatten

import popsim.types as ptypes

"""
Much of Jax is designed around the concept of mapping over "PyTrees".
Thus, it is useful to have a library of common functions to manipulate them.
See the Jax documentation for more information:
    https://jax.readthedocs.io/en/latest/pytrees.html
"""


def get_instances_from_tree_leaves(tree: PyTree[typing.Any], type_: type) -> list[typing.Any]:
    """Get instances of a specific type from the leaves of a PyTree.

    Args:
        tree (PyTree[typing.Any]): A PyTree.
        type_ (type): The type to search for.

    Returns:
        list[typing.Any]: A list of instances of the specified type.
    """

    def func(x):
        return isinstance(x, type_)

    return [x for x in jax.tree.leaves(tree, is_leaf=func) if func(x)]


def tree_transpose(
    tree: list[PyTree[ArrayLike | xr.Variable | xr.DataArray]] | PyTree[Array | xr.Variable | xr.DataArray],
    extra_dim_name: str | None = None,
) -> PyTree[Array | xr.Variable | xr.DataArray] | list[PyTree[ArrayLike | xr.Variable | xr.DataArray]]:
    """Transpose back and forth between a list of PyTrees and a single PyTree of arrays. This function handles both the forward and inverse cases:

        1. (Forward) A list of PyTrees -> PyTree of arrays
        2. (Inverse) PyTree of arrays -> list of PyTrees

    It will automatically determine the input type and perform the appropriate transposition. Note that in the Inverse case, it is required that all leaves have the same size in the leading dimension. If there are xarray types in the tree, the dimension to add/remove must be specified.

    !!! Example

        ```python
        # List of PyTrees to PyTree of arrays
        seq_of_trees = [{"a": 0.0, "b": 1.0}, {"a": 2.0, "b": 3.0}]
        tree_of_arrays = tree_transpose(seq_of_trees)
        # Result: {"a": jnp.array([0.0, 2.0]), "b": jnp.array([1.0, 3.0])}

        # PyTree of arrays to list of PyTrees
        tree_of_arrays = {"a": jnp.array([0.0, 2.0]), "b": jnp.array([1.0, 3.0])}
        seq_of_trees = tree_transpose(tree_of_arrays)
        # Result: [{"a": 0.0, "b": 1.0}, {"a": 2.0, "b": 3.0}]

        # List of xr.DataArray to xr.DataArray
        seq_of_xr = [xr.DataArray([0.0, 1.0], dims="x"), xr.DataArray([2.0, 3.0], dims="x")]
        xr_array = tree_transpose(seq_of_xr, extra_dim_name="new_dim")
        # Result: xr.DataArray([[0.0, 1.0], [2.0, 3.0]], dims=("new_dim", "x"))
        ```

    Args:
        tree (typing.Union[list[PyTree[ArrayLike  |  xr.Variable  |  xr.DataArray]], PyTree[Array  |  xr.Variable  |  xr.DataArray]]): PyTree that can contain ArrayLike, xr.Variable, and xr.DataArray.
        extra_dim_name (typing.Optional[str], optional): The name of the extra dimension that gets added/removed when transposing between a list of PyTrees and a PyTree of arrays. Necessary if there are xarray types in the PyTree. Defaults to None.

    Returns:
        typing.Union[PyTree[Array | xr.Variable | xr.DataArray], list[PyTree[ArrayLike | xr.Variable | xr.DataArray]]]: transposed tree.
    """

    # Check if there are any xr.Variable instances.
    xr_vars = get_instances_from_tree_leaves(tree, xr.Variable)
    if len(xr_vars) > 0 and extra_dim_name is None:
        raise ValueError("The extra dimension name must be specified when there are xarray types in the tree.")

    # The direction determines whether the extra dimension is added (list of trees -> tree)
    # or removed (tree -> list of trees). dims_change_on_unflatten only sees the dims tuple,
    # not the data, so the decision must be made up front.
    if isinstance(tree, list):
        if len(tree) > 1:
            # jnp.stack adds a leading axis of size len(tree).
            def dims_change_fn(dims):
                return (extra_dim_name, *dims)
        else:
            # Single-tree forward case: leaves are not stacked, so dims are unchanged.
            def dims_change_fn(dims):
                return dims
    else:
        # Inverse case: x[i] removes the leading axis.
        def dims_change_fn(dims):
            return tuple(d for d in dims if d != extra_dim_name)

    with dims_change_on_unflatten(dims_change_fn):
        return _tree_transpose(tree)


def _tree_transpose(
    tree: list[PyTree[ArrayLike]] | PyTree[Array],
) -> PyTree[Array] | list[PyTree[ArrayLike]]:
    # Check if the input is a sequence of PyTrees
    if isinstance(tree, list):
        if len(tree) == 0:
            return {}

        if len(tree) == 1:
            # Single tree: no stacking needed. Leaves keep their original shapes,
            # including legitimate size-1 dimensions.
            result = jax.tree.map(jnp.asarray, tree[0])
        else:

            def fun(*xs):
                # jnp.stack adds exactly one leading axis of size len(tree).
                # Legitimate size-1 dimensions in the leaves are preserved.
                return jnp.stack(xs)

            result = jax.tree.map(fun, *tree)
        return result

    # If not a sequence, assume it's a PyTree of arrays
    elif isinstance(tree, PyTree):
        # Expect all leaves to have the same size in the leading dimension
        leaves = jax.tree.leaves(tree)

        # If there are no leaves, return an empty list.
        if len(leaves) == 0:
            return []

        # If all leaves are scalars, return the original tree in a list.
        if all(leaf.ndim == 0 for leaf in leaves):
            return [tree]

        # Check that all leaves have the same size in the leading dimension
        leaf_leading_sizes = [x.shape[0] for x in leaves]

        if not all(size == leaf_leading_sizes[0] for size in leaf_leading_sizes):
            raise ValueError("All leaves must have the same size in the leading dimension.")

        # Get the number of trees we need to create.
        n_trees = leaf_leading_sizes[0]

        if n_trees == 0:
            return [tree]

        # Create a function to extract the i-th tree.
        def extract_ith_element(i, tree):
            return jax.tree.map(lambda x: x[i], tree)

        # Use a list comprehension to create a list of trees
        return [extract_ith_element(i, tree) for i in range(n_trees)]


def leaves_as_array(tree: PyTree[ArrayLike]) -> Array:
    """Get the leaves of a PyTree as a single array. Note: this currently does not preserve dictionary order! https://github.com/google/jax/issues/4085

    Args:
        tree (PyTree[ArrayLike]): A PyTree of ArrayLike.

    Returns:
        Array: The leaves of the PyTree as a single array.
    """
    return jnp.atleast_1d(jnp.array(jax.tree.leaves(tree)))


def build_ordered_dict(keys: Array, vals: Array) -> collections.OrderedDict:
    """Create an ordered dictionary from two arrays. Note: the usage of ordered dictionaries is important because Jax can accidentally sort non-ordered dictionaries. https://github.com/google/jax/issues/4085

    Args:
        keys (Array): keys for the dictionary.
        vals (Array): values for the dictionary.

    Returns:
        collections.OrderedDict: An ordered dictionary with keys and values.
    """
    return collections.OrderedDict(zip(keys, vals, strict=True))


def get_key(key: tu.SequenceKey | tu.DictKey | tu.GetAttrKey | tu.FlattenedIndexKey | str) -> int | typing.Hashable | str:  # type: ignore  # noqa: PGH003
    """The different key types in Jax have different accessors. This is a wrapper function to get the key value.

    Args:
        key (tu.SequenceKey | tu.DictKey | tu.GetAttrKey | tu.FlattenedIndexKey | str): key to access.

    Returns:
        int | typing.Hashable | str:: key value.
    """
    if isinstance(key, tu.SequenceKey):
        return key.idx
    elif isinstance(key, tu.DictKey):
        return key.key
    elif isinstance(key, tu.GetAttrKey):
        return key.name
    elif isinstance(key, tu.FlattenedIndexKey):
        return key.key
    elif isinstance(key, str):
        return key
    else:
        raise ValueError(f"Key type {type(key)} not recognized.")


def any_nonfinite(tree: PyTree[typing.Any], nan_only: bool = False) -> Array:
    """Check for any NaN or infinity in the array-like leaves of a PyTree.

    Args:
        tree (PyTree[typing.Any]): the tree to check.
        nan_only (bool, optional): whether an infinity passes, so only a NaN counts. Defaults to False.

    Returns:
        Array: scalar bool, whether any NaN or infinity is present, or any NaN with nan_only.
    """
    # Work on flat leaves only: both mapping to scalars and eqx.filter would rebuild
    # xarray types with changed leaves (scalars or None placeholders), which fails
    # xarray_jax's dims-vs-shape and coordinate-size validation on unflatten.
    leaves = [x for x in jax.tree.leaves(tree) if eqx.is_array_like(x)]
    leaves_flagged = []
    for leaf in leaves:
        if nan_only:
            mask_flagged = jnp.isnan(leaf)
        else:
            mask_finite = jnp.isfinite(leaf)
            mask_flagged = jnp.logical_not(mask_finite)
        leaf_flagged = jnp.any(mask_flagged)
        leaves_flagged.append(leaf_flagged)
    leaves_flagged_array = jnp.array(leaves_flagged, dtype=bool)
    return jnp.any(leaves_flagged_array)


def keypath_to_string(keypath: tuple[ptypes.PyTreeKey]) -> str:
    """Convert a keypath to a string that looks pretty.

    Args:
        keypath (tuple[ptypes.PyTreeKey]): A keypath generated by e.g. jax.tree_util.tree_leaves_with_path.

    Returns:
        str: A string representation of the keypath.
    """

    def string_func(x: ptypes.PyTreeKey) -> str:
        key = get_key(x)
        if isinstance(key, Enum | IntEnum):
            # For enums, return the name of the class of the enum and the name of the enum value.
            # For example, an instance of Impurity.Tungsten would return "Impurity.Tungsten".
            type_name = key.__class__.__name__
            return f"{type_name}.{key.name}"
        return str(key)

    strings = [string_func(x) for x in keypath]

    # For some reason, there is often a leading dot in the keypath.
    strings = [x.lstrip(".") for x in strings]

    # The gui also does show quantities between <>.
    strings = [x.replace("<", "").replace(">", "") for x in strings]

    # Strip away brackets.
    strings = [x.replace("[", "").replace("]", "") for x in strings]

    # Finally strip away unnecessary quotes.
    strings = [x.replace("'", "") for x in strings]

    return ".".join(strings)


def to_json_compatible(tree: PyTree) -> dict:
    """Convert a PyTree to a JSON-compatible dictionary.

    Args:
        tree (PyTree): the tree to convert.

    Returns:
        dict: the JSON-compatible dictionary.
    """
    tree_dict = ocp.tree.serialize_tree(tree, keep_empty_nodes=True)

    # Convert all ArrayLike leaves to lists.
    # Keep valid types as they are. Valid types are from the JSON schema:
    #   https://json-schema.org/understanding-json-schema/reference/type
    # All other types are not JSON compatible, so we convert them to strings via repr.
    def convert(x):
        if isinstance(x, Array):
            return x.tolist()
        elif isinstance(x, ArrayLike):
            return np.asarray(x).tolist()
        elif isinstance(x, str | int | float | bool | type(None)):
            return x
        elif isinstance(x, Enum):
            return x.value
        else:
            return repr(x)

    tree_dict = jax.tree.map(convert, tree_dict)
    return tree_dict


def convert_to_real(pytree: PyTree, check: bool = True) -> PyTree:
    """Convert complex numbers to real numbers. If check is True, it will raise an error if the imaginary part is non-zero.

    Args:
        pytree (PyTree): the PyTree to convert.
        check (bool, optional): Whether or not ot raise an error if an imaginary part is non-zero. Defaults to True.

    Returns:
        PyTree: the PyTree with complex numbers converted to real numbers.
    """

    def convert_to_real(x):
        if jnp.iscomplexobj(x):
            # Check that the imaginary part is zero.
            if check and not jnp.all(jnp.imag(x) == 0):
                raise ValueError("Complex number has non-zero imaginary part.")
            return jnp.real(x)
        return x

    return jax.tree.map(convert_to_real, pytree)

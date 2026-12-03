from collections.abc import Callable
from dataclasses import field, fields, is_dataclass, replace

import equinox as eqx
import jax
from jaxtyping import PyTree


def discrete_time_field(**kwargs) -> field:
    """Helper to construct a field with the metadata that it is a discrete time state.

    Args:
        default (Any, optional): Default value of the field. Defaults to None.

    Returns:
        field: constructed field.
    """
    metadata = kwargs.pop("metadata", {})
    metadata["discrete_state"] = True
    return field(metadata=metadata, **kwargs)


def no_save_field(**kwargs) -> field:
    """Helper to construct a field with the metadata that it should not be saved.

    Args:
        default (Any, optional): Default value of the field. Defaults to None.

    Returns:
        field: constructed field.
    """
    metadata = kwargs.pop("metadata", {})
    metadata["no_save"] = True
    return field(metadata=metadata, **kwargs)


def discrete_no_save_field(**kwargs) -> field:
    """Helper to construct a field with both discrete time and no_save metadata.

    Args:
        default (Any, optional): Default value of the field. Defaults to None.

    Returns:
        field: constructed field with both discrete_state and no_save metadata.
    """
    metadata = kwargs.pop("metadata", {})
    metadata["discrete_state"] = True
    metadata["no_save"] = True
    return field(metadata=metadata, **kwargs)


def is_discrete_time(f: field) -> bool:
    """Check if a field is a discrete time state.

    Args:
        f (field): field to check.

    Returns:
        bool: whether the field is a discrete time state.
    """
    return f.metadata.get("discrete_state", False)


def is_no_save(f: field) -> bool:
    """Check if a field is marked as no_save.

    Args:
        f (field): field to check.

    Returns:
        bool: whether the field is marked as no_save.
    """
    return f.metadata.get("no_save", False)


def _is_dataclass_instance(obj) -> bool:
    """Whether obj is an instance of a dataclass, not a dataclass type"""
    return is_dataclass(obj) and not isinstance(obj, type)


def _is_not_container(node) -> bool:
    """Whether node is anything but a dict, list, or tuple, the containers a filter spec is searched through"""
    return not isinstance(node, dict | list | tuple)


def create_filter_spec(obj: PyTree, field_condition: Callable[[field], bool]) -> PyTree:
    """Create the filter spec of a state: True at the dataclass fields that satisfy a condition, False everywhere else.

    A field that satisfies the condition is marked as a whole, whatever it holds.
    Any other field is searched for dataclasses, directly and through dicts, lists, and tuples,
    so a labeled field counts wherever its dataclass sits in the state.
    A dataclass without a marked field at any depth is False as a whole, like every other value that is not a container.

    Args:
        obj (PyTree): dataclass to create the filter spec for, or a dict, list, or tuple that may hold dataclasses.
        field_condition (Callable[[field], bool]): Function that defines the condition for each field.

    Returns:
        PyTree: Filter spec, a prefix of the structure of obj that equinox filters accept.
            A dataclass holding a marked field is rebuilt with dataclasses.replace, so its class has to accept booleans for its fields.
    """
    if not _is_dataclass_instance(obj):

        def _node_filter_spec(node):
            if _is_dataclass_instance(node):
                return create_filter_spec(node, field_condition)
            return False

        # Only dicts, lists, and tuples are searched, every other node is handed over whole:
        # a dataclass gets its filter spec, and anything else (an array, an xarray object, None) is False as a whole.
        return jax.tree.map(_node_filter_spec, obj, is_leaf=_is_not_container)

    def is_static_field(f: field) -> bool:
        return f.metadata.get("static", False)

    non_static_fields = [f for f in fields(obj) if not is_static_field(f)]

    field_filter_spec = {}
    for f in non_static_fields:
        if field_condition(f):
            field_filter_spec[f.name] = True
        else:
            field_value = getattr(obj, f.name)
            field_filter_spec[f.name] = create_filter_spec(field_value, field_condition)

    # Without a marked field the dataclass is never rebuilt:
    # replace() runs the __init__ and the converters of the class, which need not accept booleans (an equinox layer).
    filter_spec_leaves = jax.tree.leaves(field_filter_spec)
    if all(leaf is False for leaf in filter_spec_leaves):
        return False

    return replace(
        obj,
        **field_filter_spec,
    )


def partition_discrete_cont(obj: PyTree) -> tuple[PyTree, PyTree]:
    """Partition a state into discrete time and continuous time fields.

    Args:
        obj (PyTree): state to partition, a dataclass or a dict, list, or tuple that may hold dataclasses.

    Returns:
        tuple[PyTree, PyTree]: discrete time fields, continuous time fields.
    """
    filter_spec = create_filter_spec(obj, is_discrete_time)
    return eqx.partition(obj, filter_spec)


def partition_save_no_save(obj: PyTree) -> tuple[PyTree, PyTree]:
    """Partition a state, inputs, or output into fields that should be saved and those that should not be saved.

    Args:
        obj (PyTree): pytree to partition, a dataclass or a dict, list, or tuple that may hold dataclasses.

    Returns:
        tuple[PyTree, PyTree]: fields that should be saved, fields that should not be saved.
    """
    filter_spec = create_filter_spec(obj, is_no_save)
    no_save, save = eqx.partition(obj, filter_spec)
    return save, no_save

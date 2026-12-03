from dataclasses import field

import chex
import equinox as eqx
import jax
import pytest

from popsim.field_labels import (
    create_filter_spec,
    discrete_no_save_field,
    discrete_time_field,
    no_save_field,
    partition_discrete_cont,
    partition_save_no_save,
)


@pytest.fixture
def state_classes():
    """Fixture for creating example state classes with discrete, continuous, and no-save fields."""

    @chex.dataclass
    class SubState:
        discrete_foo: int = discrete_time_field(default=0)
        cont_bar: float = 2.0
        discrete_no_save_field: int = discrete_no_save_field(default=0)
        no_save_field: int = no_save_field(default=0)

    @chex.dataclass
    class State:
        example_state: int = discrete_time_field(default=0)
        example_cont: float = 0.0
        no_save_example: int = no_save_field(default=0)
        discrete_no_save_example: int = discrete_no_save_field(default=0)
        sub_state: SubState = field(default_factory=SubState)

    return State, SubState


@pytest.fixture
def state_instance(state_classes):
    """Fixture for creating an instance of the State class."""
    State, _ = state_classes
    return State()


def test_create_discrete_state_filter_spec(state_classes, state_instance):
    """
    Test that create_filter_spec correctly labels the fields of a dataclass that are discrete time states.
    """
    State, SubState = state_classes
    s = state_instance

    # Expected structure with discrete fields marked as True
    expected = State(
        example_state=True,
        example_cont=False,
        no_save_example=False,
        discrete_no_save_example=True,
        sub_state=SubState(
            discrete_foo=True,
            cont_bar=False,
            discrete_no_save_field=True,
            no_save_field=False,
        ),
    )

    # Generate filter spec with discrete time condition
    result = create_filter_spec(s, lambda f: f.metadata.get("discrete_state", False))

    chex.assert_trees_all_equal(result, expected)


def test_partition_discrete_cont(state_classes, state_instance):
    """
    Test that partition_discrete_cont correctly partitions the state into discrete and continuous components.
    """
    State, SubState = state_classes
    s = state_instance

    # Expected discrete and continuous partitions
    expected_discrete = State(
        example_state=s.example_state,
        example_cont=None,
        no_save_example=None,
        discrete_no_save_example=s.discrete_no_save_example,
        sub_state=SubState(
            discrete_foo=s.sub_state.discrete_foo,
            cont_bar=None,
            discrete_no_save_field=s.sub_state.discrete_no_save_field,
            no_save_field=None,
        ),
    )
    expected_continuous = State(
        example_state=None,
        example_cont=s.example_cont,
        no_save_example=s.no_save_example,
        discrete_no_save_example=None,
        sub_state=SubState(
            discrete_foo=None,
            cont_bar=s.sub_state.cont_bar,
            discrete_no_save_field=None,
            no_save_field=s.sub_state.no_save_field,
        ),
    )

    # Partition the state
    discretes, conts = jax.jit(partition_discrete_cont)(s)

    chex.assert_trees_all_equal(discretes, expected_discrete)
    chex.assert_trees_all_equal(conts, expected_continuous)


def test_partition_save_no_save(state_classes, state_instance):
    """
    Test that partition_save_no_save correctly partitions the state into fields to save and not to save.
    """
    State, SubState = state_classes
    s = state_instance

    # Expected saved and not saved partitions
    expected_save = State(
        example_state=s.example_state,
        example_cont=s.example_cont,
        no_save_example=None,
        discrete_no_save_example=None,
        sub_state=SubState(
            discrete_foo=s.sub_state.discrete_foo,
            cont_bar=s.sub_state.cont_bar,
            discrete_no_save_field=None,
            no_save_field=None,
        ),
    )
    expected_no_save = State(
        example_state=None,
        example_cont=None,
        no_save_example=s.no_save_example,
        discrete_no_save_example=s.discrete_no_save_example,
        sub_state=SubState(
            discrete_foo=None,
            cont_bar=None,
            discrete_no_save_field=s.sub_state.discrete_no_save_field,
            no_save_field=s.sub_state.no_save_field,
        ),
    )

    # Partition the state based on no_save fields
    saves, no_saves = jax.jit(partition_save_no_save)(s)

    chex.assert_trees_all_equal(saves, expected_save)
    chex.assert_trees_all_equal(no_saves, expected_no_save)


def test_discrete_no_save_field(state_classes, state_instance):
    """
    Test that fields marked with discrete_no_save_field are correctly identified as both discrete and no_save.
    """
    State, SubState = state_classes
    s = state_instance

    # Generate filter spec for discrete_state
    discrete_spec = create_filter_spec(s, lambda f: f.metadata.get("discrete_state", False))
    # Generate filter spec for no_save
    no_save_spec = create_filter_spec(s, lambda f: f.metadata.get("no_save", False))

    # Check that the discrete_no_save_example and discrete_no_save_field are marked in both specs
    assert getattr(discrete_spec, 'discrete_no_save_example') is True
    assert getattr(no_save_spec, 'discrete_no_save_example') is True

    assert getattr(discrete_spec.sub_state, 'discrete_no_save_field') is True
    assert getattr(no_save_spec.sub_state, 'discrete_no_save_field') is True

    # Now partition the state using both partition functions
    discretes, _ = jax.jit(partition_discrete_cont)(s)
    saves, no_saves = jax.jit(partition_save_no_save)(s)

    # The discrete_no_save_example should be in both discretes and no_saves
    assert getattr(discretes, 'discrete_no_save_example') == s.discrete_no_save_example
    assert getattr(no_saves, 'discrete_no_save_example') == s.discrete_no_save_example

    # The field should be None in the continuous and saves partitions
    _, conts = jax.jit(partition_discrete_cont)(s)
    assert getattr(conts, 'discrete_no_save_example') is None
    assert getattr(saves, 'discrete_no_save_example') is None

    # Repeat for sub_state.discrete_no_save_field
    assert getattr(discretes.sub_state, 'discrete_no_save_field') == s.sub_state.discrete_no_save_field
    assert getattr(no_saves.sub_state, 'discrete_no_save_field') == s.sub_state.discrete_no_save_field
    assert getattr(conts.sub_state, 'discrete_no_save_field') is None
    assert getattr(saves.sub_state, 'discrete_no_save_field') is None


@pytest.fixture
def container_state():
    """State whose labeled fields sit in dataclasses held by a dict, a list, and a tuple, and on fields holding a dataclass or a dict"""

    @chex.dataclass
    class Child:
        discrete_count: int = discrete_time_field(default=0)
        cont_value: float = 0.0
        scratch_value: float = no_save_field(default=0.0)

    @chex.dataclass
    class State:
        children_by_name: dict
        children_list: list
        children_tuple: tuple
        discrete_child: Child = discrete_time_field()
        scratch_child: Child = no_save_field()
        scratch_by_name: dict = no_save_field()
        cont_value: float = 0.5

    state = State(
        children_by_name={"first": Child(discrete_count=1, cont_value=1.5, scratch_value=10.5), "plain": 2.5},
        children_list=[Child(discrete_count=2, cont_value=3.5, scratch_value=11.5)],
        children_tuple=(4.5, Child(discrete_count=3, cont_value=5.5, scratch_value=12.5)),
        discrete_child=Child(discrete_count=4, cont_value=6.5, scratch_value=13.5),
        scratch_child=Child(discrete_count=5, cont_value=7.5, scratch_value=14.5),
        scratch_by_name={"child": Child(discrete_count=6, cont_value=8.5, scratch_value=15.5), "plain": 9.5},
    )
    return State, Child, state


def _sorted_leaf_values(tree) -> list[float]:
    """Leaves of a partition as sorted floats"""
    leaves = jax.tree.leaves(tree)
    return sorted(float(leaf) for leaf in leaves)


def test_filter_spec_marks_labeled_fields_inside_containers(container_state):
    """A labeled field is marked wherever its dataclass sits, and a labeled field holding a dataclass is marked whole"""
    State, Child, state = container_state
    child_spec = Child(discrete_count=True, cont_value=False, scratch_value=False)
    expected = State(
        children_by_name={"first": child_spec, "plain": False},
        children_list=[child_spec],
        children_tuple=(False, child_spec),
        discrete_child=True,
        scratch_child=child_spec,
        scratch_by_name={"child": child_spec, "plain": False},
        cont_value=False,
    )
    result = create_filter_spec(state, lambda f: f.metadata.get("discrete_state", False))
    chex.assert_trees_all_equal(result, expected)


def test_partition_discrete_cont_splits_fields_inside_containers(container_state):
    """Every leaf of the state is in exactly one partition, the discrete one holding the labeled fields at any depth"""
    _, _, state = container_state
    discretes, conts = jax.jit(partition_discrete_cont)(state)
    # The labeled counts in the containers and in the unsaved fields, then every leaf of the child labeled as a whole
    assert _sorted_leaf_values(discretes) == [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 6.5, 13.5]
    assert _sorted_leaf_values(conts) == [0.5, 1.5, 2.5, 3.5, 4.5, 5.5, 7.5, 8.5, 9.5, 10.5, 11.5, 12.5, 14.5, 15.5]


def test_partition_save_no_save_splits_fields_inside_containers(container_state):
    """A recording drops the unsaved fields at any depth, and a child or a dict labeled unsaved is dropped whole"""
    _, _, state = container_state
    saves, no_saves = jax.jit(partition_save_no_save)(state)
    # The labeled scratch values in the containers and in the discrete child,
    # then every leaf of the child and of the dict labeled as a whole
    assert _sorted_leaf_values(no_saves) == [5.0, 6.0, 7.5, 8.5, 9.5, 10.5, 11.5, 12.5, 13.5, 14.5, 15.5]
    assert _sorted_leaf_values(saves) == [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.5, 6.5]


def test_partition_leaves_dataclass_without_labels_whole():
    """A dataclass without a labeled field is never rebuilt, so one whose constructor takes no field values partitions too"""

    @chex.dataclass
    class State:
        layers_by_name: dict
        layer: eqx.nn.Linear
        discrete_count: int = discrete_time_field(default=0)

    key = jax.random.key(0)
    layer = eqx.nn.Linear(2, 3, key=key)
    state = State(layers_by_name={"first": layer}, layer=layer, discrete_count=7)

    result = create_filter_spec(state, lambda f: f.metadata.get("discrete_state", False))
    expected = State(layers_by_name={"first": False}, layer=False, discrete_count=True)
    chex.assert_trees_all_equal(result, expected)

    discretes, conts = partition_discrete_cont(state)
    num_layer_leaves = len(jax.tree.leaves(layer))
    assert jax.tree.leaves(discretes) == [7]
    assert len(jax.tree.leaves(conts)) == 2 * num_layer_leaves

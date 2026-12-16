import numpy as np
import pytest

from splitaudit import group_sizes, merge_keys


def test_single_key_groups_equal_values():
    assert merge_keys(["a", "b", "a"]).tolist() == ["G00000", "G00001", "G00000"]


def test_grouping_is_transitive_across_keys():
    # A~B by the first key, B~C by the second: all three must land together
    out = merge_keys(["s1", "s1", "s2"], ["f1", "f2", "f2"])
    assert len(set(out.tolist())) == 1


def test_labels_are_ordered_by_first_appearance():
    assert merge_keys(["z", "y", "z"]).tolist() == ["G00000", "G00001", "G00000"]


def test_labels_do_not_depend_on_row_order():
    a = merge_keys(["a", "b", "a"], ["x", "y", "z"])
    b = merge_keys(["b", "a", "a"], ["y", "x", "z"])
    def partition(labels):
        return {frozenset(np.where(np.asarray(labels) == g)[0].tolist()) for g in set(labels)}
    assert partition(a.tolist()) == partition([b[1], b[0], b[2]])


def test_mismatched_lengths_raise():
    with pytest.raises(ValueError):
        merge_keys(["a", "b"], ["x"])


def test_no_columns_raises():
    with pytest.raises(ValueError):
        merge_keys()


def test_group_sizes_counts_rows():
    assert group_sizes(["G00000", "G00000", "G00001"]) == {"G00000": 2, "G00001": 1}

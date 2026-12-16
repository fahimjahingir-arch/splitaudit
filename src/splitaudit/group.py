"""Grouping molecules so that related ones cannot straddle a train/test boundary."""

from __future__ import annotations

import numpy as np


def merge_keys(*key_columns) -> np.ndarray:
    """Transitive closure of several grouping keys (union-find).

    Two rows share a group if they agree on *any* key column, and grouping is transitive: if A
    and B share a scaffold and B and C are stereoisomers, all three stay together. Grouping on
    each key separately is not enough, and this is the usual reason a "scaffold split" still
    leaks.

    Returns deterministic labels ``G00000...`` numbered by first appearance, so the result does
    not depend on dict ordering or on the order rows were loaded in.

    >>> merge_keys(["a", "a", "b"], ["x", "y", "y"]).tolist()
    ['G00000', 'G00000', 'G00000']
    """
    columns = [np.asarray(c, dtype=object) for c in key_columns]
    if not columns:
        raise ValueError("at least one key column is required")
    n = len(columns[0])
    if any(len(c) != n for c in columns):
        raise ValueError("all key columns must have the same length")

    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]      # path halving
            i = parent[i]
        return i

    def union(i: int, j: int) -> None:
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[max(ri, rj)] = min(ri, rj)  # keep the earliest row as the root

    for col, values in enumerate(columns):
        first_seen: dict = {}
        for i, v in enumerate(values):
            key = (col, v)
            if key in first_seen:
                union(first_seen[key], i)
            else:
                first_seen[key] = i

    labels: dict = {}
    out = np.empty(n, dtype=object)
    for i in range(n):
        root = find(i)
        if root not in labels:
            labels[root] = f"G{len(labels):05d}"
        out[i] = labels[root]
    return out


def group_sizes(groups) -> dict:
    """Group label -> number of rows, for reporting."""
    labels, counts = np.unique(np.asarray(groups, dtype=object), return_counts=True)
    return dict(zip(labels.tolist(), counts.tolist()))

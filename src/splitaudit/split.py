"""Make a split that the audit will pass."""

from __future__ import annotations

import numpy as np

from .chem import flat_key, scaffold_key
from .group import merge_keys


def molecule_groups(smiles, generic_scaffold: bool = False) -> np.ndarray:
    """Group molecules by scaffold *or* stereochemistry, applied transitively.

    Grouping on the scaffold alone is the common recipe and it leaks: stereoisomers often have
    different scaffold SMILES but identical fingerprints, so a scaffold splitter is free to put
    one in train and one in test.
    """
    smiles = list(smiles)
    return merge_keys([scaffold_key(s, generic_scaffold) for s in smiles],
                      [flat_key(s) for s in smiles])


def grouped_split(smiles, test_size: float = 0.2, seed: int = 0,
                  groups=None, generic_scaffold: bool = False) -> np.ndarray:
    """Split so that no group is divided. Returns an array of ``"train"``/``"test"``.

    Groups are shuffled with ``seed`` and assigned to test until the target size is reached, so
    the result is deterministic and the test fraction is approximate: whole groups move, and a
    group cannot be half held out without reintroducing the leak this exists to prevent.
    """
    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1")
    smiles = list(smiles)
    groups = np.asarray(molecule_groups(smiles, generic_scaffold) if groups is None else groups,
                        dtype=object)
    if len(groups) != len(smiles):
        raise ValueError("groups must have one entry per molecule")

    labels, counts = np.unique(groups, return_counts=True)
    order = np.random.default_rng(seed).permutation(len(labels))

    target = test_size * len(smiles)
    in_test, taken = set(), 0
    for i in order:
        if taken >= target:
            break
        in_test.add(labels[i])
        taken += counts[i]

    return np.array(["test" if g in in_test else "train" for g in groups], dtype=object)

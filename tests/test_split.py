import numpy as np

from splitaudit import audit_split, grouped_split, molecule_groups

STEREO_PAIR = ["C[C@H](N)C(=O)O", "C[C@@H](N)C(=O)O"]
RING_SERIES = ["c1ccccc1O", "c1ccccc1N", "c1ccccc1C"]
OTHERS = ["CCCCCC", "C1CCCCC1", "c1ccncc1", "CC(=O)Oc1ccccc1C(=O)O", "CCN(CC)CC"]


def test_stereoisomers_never_straddle_the_boundary():
    mols = STEREO_PAIR + OTHERS
    for seed in range(8):
        split = grouped_split(mols, test_size=0.4, seed=seed)
        assert split[0] == split[1], f"stereo pair was separated at seed {seed}"


def test_a_shared_scaffold_keeps_molecules_together():
    groups = molecule_groups(RING_SERIES)
    assert len(set(groups.tolist())) == 1


def test_the_split_is_deterministic_for_a_seed():
    mols = RING_SERIES + OTHERS
    assert grouped_split(mols, seed=3).tolist() == grouped_split(mols, seed=3).tolist()


def test_different_seeds_can_give_different_splits():
    mols = RING_SERIES + OTHERS
    assert any(grouped_split(mols, seed=s).tolist() != grouped_split(mols, seed=0).tolist()
               for s in range(1, 10))


def test_the_resulting_split_passes_its_own_audit():
    mols = STEREO_PAIR + RING_SERIES + OTHERS
    split = grouped_split(mols, test_size=0.4, seed=1)
    train = [m for m, s in zip(mols, split) if s == "train"]
    test = [m for m, s in zip(mols, split) if s == "test"]
    if test:
        assert audit_split(train, test).identical == 0


def test_both_sides_are_non_empty_for_a_reasonable_request():
    split = grouped_split(RING_SERIES + OTHERS, test_size=0.3, seed=0)
    assert set(split.tolist()) == {"train", "test"}


def test_an_impossible_test_size_is_rejected():
    import pytest
    with pytest.raises(ValueError):
        grouped_split(OTHERS, test_size=1.5)


def test_precomputed_groups_are_respected():
    mols = OTHERS
    groups = np.array(["A"] * len(mols), dtype=object)      # one group: cannot be divided
    split = grouped_split(mols, test_size=0.5, seed=0, groups=groups)
    assert len(set(split.tolist())) == 1

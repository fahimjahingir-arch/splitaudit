from splitaudit import flat_key, max_similarity, morgan_fps, scaffold_key
from splitaudit.chem import ACYCLIC
import pytest


def test_stereoisomers_share_a_flat_key():
    assert flat_key("C[C@H](N)C(=O)O") == flat_key("C[C@@H](N)C(=O)O")


def test_flat_key_separates_genuinely_different_molecules():
    assert flat_key("CCO") != flat_key("CCN")


def test_acyclic_molecules_get_an_explicit_label():
    assert scaffold_key("CCO") == ACYCLIC


def test_scaffold_drops_substituents_but_keeps_the_ring():
    assert scaffold_key("c1ccccc1CC(=O)O") == scaffold_key("c1ccccc1CCN")


def test_identical_molecules_have_similarity_one():
    fps = morgan_fps(["c1ccccc1O"])
    assert max_similarity(fps, fps)[0] == 1.0


def test_stereoisomers_are_identical_to_a_fingerprint():
    # the whole reason stereochemistry has to be a grouping key
    a = morgan_fps(["C[C@H](N)C(=O)O"])
    b = morgan_fps(["C[C@@H](N)C(=O)O"])
    assert max_similarity(a, b)[0] == 1.0


def test_unparseable_smiles_raises_with_the_input():
    with pytest.raises(ValueError, match="not-a-molecule"):
        morgan_fps(["not-a-molecule"])


def test_similarity_against_an_empty_reference_is_zero():
    assert max_similarity(morgan_fps(["CCO"]), [])[0] == 0.0

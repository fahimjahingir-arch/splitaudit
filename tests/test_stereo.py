"""The stereo mode: whether two enantiomers are the same molecule depends on the model.

A 2D fingerprint model cannot tell (R)- from (S)-, so a split that puts one in train and the
other in test has leaked. A 3D-aware model can, so the same split has not. The audit cannot infer
which is the case, so the mode is explicit - and a report records which one produced it, because
a leak rate from one mode must never be quoted against the other.
"""
from __future__ import annotations

import pytest

from splitaudit import audit, split
from splitaudit.chem import flat_key, morgan_fps, stereo_key

#: A chiral pair (the ibuprofen enantiomers), plus a molecule with a genuinely different
#: Bemis-Murcko scaffold. Benzocaine was the first choice and was wrong: its scaffold is bare
#: benzene, which is also ibuprofen's, so all three landed in one group and the test that was
#: meant to show enantiomer merging proved nothing.
R_IBU = "C[C@@H](c1ccc(CC(C)C)cc1)C(=O)O"
S_IBU = "C[C@H](c1ccc(CC(C)C)cc1)C(=O)O"
OTHER = "Cn1cnc2c1c(=O)n(C)c(=O)n2C"          # caffeine: fused purinedione scaffold


class TestKeys:
    def test_the_stereo_free_key_merges_enantiomers(self):
        assert flat_key(R_IBU) == flat_key(S_IBU)

    def test_the_stereo_preserving_key_separates_them(self):
        assert stereo_key(R_IBU) != stereo_key(S_IBU)

    def test_both_keys_agree_on_an_achiral_molecule(self):
        assert flat_key(OTHER) == stereo_key(OTHER)


class TestFingerprints:
    def test_plain_ecfp_cannot_tell_enantiomers_apart(self):
        """The fact that makes the default mode correct for a 2D model."""
        a, b = morgan_fps([R_IBU, S_IBU], chirality=False)
        assert list(a.GetOnBits()) == list(b.GetOnBits())

    def test_chirality_aware_ecfp_can(self):
        a, b = morgan_fps([R_IBU, S_IBU], chirality=True)
        assert list(a.GetOnBits()) != list(b.GetOnBits())

    def test_chirality_does_not_change_an_achiral_molecule(self):
        a, = morgan_fps([OTHER], chirality=False)
        b, = morgan_fps([OTHER], chirality=True)
        assert list(a.GetOnBits()) == list(b.GetOnBits())


class TestGrouping:
    def test_group_mode_puts_enantiomers_in_one_group(self):
        g = split.molecule_groups([R_IBU, S_IBU, OTHER], stereo="group")
        assert g[0] == g[1] and g[0] != g[2]

    def test_distinguish_mode_still_groups_them_when_the_scaffold_matches(self):
        """Enantiomers share a Bemis-Murcko scaffold, so scaffold grouping alone keeps them
        together anyway. The mode changes the *identity* rule, not the scaffold rule - worth
        pinning so nobody expects distinguish to split a scaffold."""
        g = split.molecule_groups([R_IBU, S_IBU, OTHER], stereo="distinguish")
        assert g[0] == g[1]

    def test_an_unknown_mode_is_refused(self):
        with pytest.raises(ValueError, match="stereo must be one of"):
            split.molecule_groups([OTHER], stereo="ignore")

    def test_the_default_is_group(self):
        a = split.molecule_groups([R_IBU, S_IBU, OTHER])
        b = split.molecule_groups([R_IBU, S_IBU, OTHER], stereo="group")
        assert list(a) == list(b)

    def test_grouped_split_accepts_the_mode(self):
        parts = split.grouped_split([R_IBU, S_IBU, OTHER], test_size=0.34, seed=0,
                                    stereo="distinguish")
        assert len(parts) == 3


class TestAudit:
    def test_an_enantiomer_in_training_is_a_leak_under_group(self):
        r = audit.audit_split([R_IBU], [S_IBU], stereo="group")
        assert r.identical == 1
        assert r.stereo_twin == 1
        assert r.leak_rate == 1.0

    def test_and_is_not_a_leak_under_distinguish(self):
        """The whole point of the mode: for a 3D-aware model these are different molecules."""
        r = audit.audit_split([R_IBU], [S_IBU], stereo="distinguish")
        assert r.identical == 0
        assert r.stereo_twin == 0
        assert r.leak_rate == 0.0

    def test_the_same_molecule_is_a_leak_under_both(self):
        for mode in ("group", "distinguish"):
            r = audit.audit_split([R_IBU], [R_IBU], stereo=mode)
            assert r.identical == 1, mode
            assert r.stereo_twin == 1, mode

    def test_the_report_records_which_mode_produced_it(self):
        """Two reports are not comparable, so each has to say which rule it used."""
        assert audit.audit_split([R_IBU], [S_IBU], stereo="group").stereo == "group"
        d = audit.audit_split([R_IBU], [S_IBU], stereo="distinguish")
        assert d.stereo == "distinguish"
        assert d.to_dict()["stereo"] == "distinguish"

    def test_an_unknown_mode_is_refused(self):
        with pytest.raises(ValueError, match="stereo must be"):
            audit.audit_split([R_IBU], [S_IBU], stereo="maybe")

    def test_an_empty_test_set_still_records_the_mode(self):
        assert audit.audit_split([R_IBU], [], stereo="distinguish").stereo == "distinguish"

    def test_the_default_mode_is_unchanged_from_before_this_feature(self):
        """Existing callers must get exactly what they got before."""
        a = audit.audit_split([R_IBU, OTHER], [S_IBU])
        b = audit.audit_split([R_IBU, OTHER], [S_IBU], stereo="group")
        assert a.to_dict() == b.to_dict()


class TestDistinguishIsApproximate:
    """Chirality-aware ECFP does not always separate enantiomers, and the docs must not pretend.

    When a stereocentre's substituents are symmetric out to the fingerprint radius, both
    configurations hash to the same environment. RDKit perceives the opposing chiral tags and the
    canonical SMILES differ; the bits still match, at any width. So under "distinguish" the
    structural count is exact and the fingerprint count is an upper bound.
    """

    #: A real pair from TDC's hERG set, differing at one stereocentre.
    A = "CC(C)(O)[C@H]1C=CC([C@H](c2cc[n+]([O-])cc2)c2ccc(OC(F)F)c(OC(F)F)c2)C1"
    B = "CC(C)(O)[C@H]1C=CC([C@@H](c2cc[n+]([O-])cc2)c2ccc(OC(F)F)c(OC(F)F)c2)C1"

    def test_rdkit_sees_the_difference(self):
        assert stereo_key(self.A) != stereo_key(self.B)

    def test_but_the_chirality_aware_fingerprint_does_not(self):
        a, b = morgan_fps([self.A, self.B], chirality=True)
        assert list(a.GetOnBits()) == list(b.GetOnBits())

    def test_and_widening_the_fingerprint_does_not_help(self):
        """Proves it is not a hash collision: more bits would fix a collision."""
        a, b = morgan_fps([self.A, self.B], chirality=True, n_bits=16384)
        assert list(a.GetOnBits()) == list(b.GetOnBits())

    def test_so_the_structure_count_is_the_firm_one(self):
        r = audit.audit_split([self.A], [self.B], stereo="distinguish")
        assert r.stereo_twin == 0        # exact: different compounds
        assert r.identical == 1          # upper bound: the bits cannot tell

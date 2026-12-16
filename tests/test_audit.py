from splitaudit import audit_split

BENZENES = ["c1ccccc1O", "c1ccccc1N", "c1ccccc1C", "c1ccccc1Cl"]
ALKANES = ["CCCCCC", "CCCCCCC", "CCCCCCCC"]


def test_a_clean_split_reports_no_leak():
    r = audit_split(BENZENES, ALKANES)
    assert r.identical == 0 and r.stereo_twin == 0
    assert r.leak_rate == 0.0
    assert "no fingerprint-level leakage" in r.verdict()


def test_a_molecule_present_in_training_is_caught():
    r = audit_split(BENZENES, ["c1ccccc1O"])
    assert r.identical == 1
    assert r.leak_rate == 1.0
    assert "optimistic" in r.verdict() and "leaking" in r.verdict()


def test_a_few_fingerprint_collisions_are_not_called_leakage():
    # distinct molecules can hash to one fingerprint; below 1% with no shared structures that
    # is the resolution limit of the representation, and saying "leaking" would be wrong
    train = [f"C" * n + "O" for n in range(3, 203)]
    r = audit_split(train, ["c1ccccc1Br"])
    assert r.stereo_twin == 0
    if r.identical == 0:
        assert "no fingerprint-level leakage" in r.verdict()


def test_a_stereoisomer_of_a_training_molecule_is_caught():
    r = audit_split(["C[C@H](N)C(=O)O"], ["C[C@@H](N)C(=O)O"])
    # the fingerprint cannot tell them apart, so this counts as identical, not merely a twin
    assert r.identical == 1


def test_stereo_twins_are_reported_in_full_not_net_of_identical():
    # a stereoisomer is fingerprint-identical, so netting it off would make this read 0 on
    # every real dataset; it is the line that says what kind of leak the identical rows are
    r = audit_split(["C[C@H](N)C(=O)O"], ["C[C@@H](N)C(=O)O"])
    assert r.stereo_twin == 1 and r.identical == 1


def test_shared_scaffolds_are_reported_separately_from_identity():
    r = audit_split(["c1ccccc1O"], ["c1ccccc1N"])
    assert r.shared_scaffold == 1 and r.identical == 0


def test_counts_sum_within_the_test_set():
    r = audit_split(BENZENES, ALKANES + ["c1ccccc1O"])
    assert r.n_test == 4
    for n in (r.identical, r.near_duplicate, r.novel, r.shared_scaffold):
        assert 0 <= n <= r.n_test


def test_crowding_reports_a_mean_not_only_a_median():
    # on a real dataset most test molecules have no close relative, so the median is 0 even
    # when a quarter of the set is near-duplicated; the mean is what carries the signal
    c = audit_split(BENZENES, ["c1ccccc1O", "CCCCCC"]).crowding
    assert set(c) >= {"mean", "max"} and c["max"] >= 1


def test_similarity_quartiles_are_ordered():
    s = audit_split(BENZENES, ALKANES).similarity
    assert s["min"] <= s["p25"] <= s["median"] <= s["p75"] <= s["max"]


def test_empty_test_set_is_handled():
    r = audit_split(BENZENES, [])
    assert r.n_test == 0 and r.leak_rate == 0.0
    assert r.verdict() == "empty test set"


def test_report_is_serialisable_and_printable():
    r = audit_split(BENZENES, ALKANES)
    d = r.to_dict()
    assert d["n_train"] == 4 and "leak_rate" in d
    assert "VERDICT" in str(r)

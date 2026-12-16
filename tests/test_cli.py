import pandas as pd
import pytest

from splitaudit.cli import main

CLEAN = ["c1ccccc1O", "c1ccccc1N", "CCCCCC"]
OTHER = ["C1CCCCC1", "CCN(CC)CC"]


def write(tmp_path, name, smiles, col="smiles"):
    p = tmp_path / name
    pd.DataFrame({col: smiles}).to_csv(p, index=False)
    return str(p)


def test_audit_exits_zero_on_a_clean_split(tmp_path, capsys):
    code = main(["audit", write(tmp_path, "tr.csv", CLEAN), write(tmp_path, "te.csv", OTHER)])
    assert code == 0
    assert "VERDICT" in capsys.readouterr().out


def test_audit_exits_non_zero_when_the_split_leaks(tmp_path):
    # a non-zero exit is what lets a CI job fail on a leaking split
    assert main(["audit", write(tmp_path, "tr.csv", CLEAN),
                 write(tmp_path, "te.csv", ["c1ccccc1O"])]) == 1


def test_audit_can_emit_json(tmp_path, capsys):
    main(["audit", write(tmp_path, "tr.csv", CLEAN), write(tmp_path, "te.csv", OTHER), "--json"])
    import json
    assert json.loads(capsys.readouterr().out)["n_train"] == 3


def test_a_missing_column_is_reported_with_the_file(tmp_path):
    path = write(tmp_path, "tr.csv", CLEAN, col="structure")
    with pytest.raises(SystemExit, match="structure"):
        main(["audit", path, path])


def test_split_writes_a_split_column(tmp_path):
    out = tmp_path / "out.csv"
    main(["split", write(tmp_path, "d.csv", CLEAN + OTHER), "--out", str(out),
          "--test-size", "0.4"])
    assert set(pd.read_csv(out)["split"]) <= {"train", "test"}


def test_a_custom_smiles_column_is_honoured(tmp_path, capsys):
    path = write(tmp_path, "d.csv", CLEAN, col="structure")
    main(["audit", path, path, "--smiles-col", "structure"])
    assert "3 train" in capsys.readouterr().out

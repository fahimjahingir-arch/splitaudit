"""Worked example: audit the three hERG splits.

Needs the splits file from the hERG benchmark repository:
    https://github.com/fahimjahingir-arch/herg-scaffold-split-benchmark
    data/splits/herg_karim_splits.csv

    python examples/herg_example.py path/to/herg_karim_splits.csv
"""

import sys

import pandas as pd

from splitaudit import audit_split

SPLITS = [("random_s0", "random split"),
          ("scaffoldonly_s0", "scaffold split (the usual recipe)"),
          ("group_s0", "scaffold + stereoisomer groups")]


def main(path: str) -> None:
    d = pd.read_csv(path)
    print(f"TDC hERG_Karim: {len(d)} curated molecules\n")
    for col, name in SPLITS:
        train = d.loc[d[col] == "train", "smiles"]
        test = d.loc[d[col] == "test", "smiles"]
        print("=" * 72)
        print(f"{name}  [{col}]")
        print("=" * 72)
        print(audit_split(train, test))
        print()


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "herg_karim_splits.csv")

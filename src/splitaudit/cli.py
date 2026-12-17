"""Command line: ``splitaudit audit`` and ``splitaudit split``."""

from __future__ import annotations

import argparse
import json
import sys

import pandas as pd

from .audit import audit_split
from .split import grouped_split


def _column(frame: pd.DataFrame, name: str, path: str) -> pd.Series:
    if name not in frame.columns:
        raise SystemExit(f"{path}: no column {name!r}; found {list(frame.columns)}")
    return frame[name].astype(str)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="splitaudit", description=__doc__)
    sub = ap.add_subparsers(dest="command", required=True)

    a = sub.add_parser("audit", help="measure leakage in an existing split")
    a.add_argument("train"), a.add_argument("test")
    a.add_argument("--smiles-col", default="smiles")
    a.add_argument("--json", action="store_true", help="print the report as JSON")
    a.add_argument("--stereo", choices=("group", "distinguish"), default="group",
                   help="group: enantiomers are the same molecule, correct for a 2D fingerprint model (default). distinguish: they are different molecules, for a model that reads 3D structure.")

    s = sub.add_parser("split", help="write a leak-free split of one file")
    s.add_argument("data")
    s.add_argument("--smiles-col", default="smiles")
    s.add_argument("--test-size", type=float, default=0.2)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--out", default="-", help="output CSV, or - for stdout")
    s.add_argument("--stereo", choices=("group", "distinguish"), default="group",
                   help="group: enantiomers are the same molecule, correct for a 2D fingerprint model (default). distinguish: they are different molecules, for a model that reads 3D structure.")

    args = ap.parse_args(argv)

    if args.command == "audit":
        train = _column(pd.read_csv(args.train), args.smiles_col, args.train)
        test = _column(pd.read_csv(args.test), args.smiles_col, args.test)
        report = audit_split(train, test, stereo=args.stereo)
        print(json.dumps(report.to_dict(), indent=2) if args.json else report)
        # a non-zero exit lets CI fail on a leaking split
        return 1 if report.identical or report.stereo_twin else 0

    frame = pd.read_csv(args.data)
    smiles = _column(frame, args.smiles_col, args.data)
    frame["split"] = grouped_split(smiles, args.test_size, args.seed,
                                   stereo=args.stereo)
    frame.to_csv(sys.stdout if args.out == "-" else args.out, index=False)
    if args.out != "-":
        counts = frame["split"].value_counts().to_dict()
        print(f"wrote {args.out}: {counts}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

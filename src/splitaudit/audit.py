"""Audit an existing train/test split for leakage.

The question this answers: of the molecules you are calling held out, how many does the model
effectively already have? A split can be scaffold-disjoint by construction and still fail this,
because scaffold identity is not the same as what a fingerprint sees.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict

import numpy as np

from .chem import flat_key, max_similarity, morgan_fps, neighbour_counts, scaffold_key

IDENTICAL = 1.0      # same fingerprint: indistinguishable to a fingerprint model
NEAR = 0.9           # a close analogue
NOVEL = 0.4          # below this, genuinely new chemistry by the usual convention


@dataclass
class AuditReport:
    n_train: int
    n_test: int
    identical: int
    near_duplicate: int
    stereo_twin: int
    shared_scaffold: int
    novel: int
    similarity: dict = field(default_factory=dict)
    crowding: dict = field(default_factory=dict)

    @property
    def leak_rate(self) -> float:
        """Share of the test set with a fingerprint-identical molecule in training."""
        return self.identical / self.n_test if self.n_test else 0.0

    def to_dict(self) -> dict:
        return asdict(self) | {"leak_rate": self.leak_rate}

    def __str__(self) -> str:
        def pct(n):
            return f"{n:5d}  ({n / self.n_test * 100:5.1f}%)" if self.n_test else f"{n:5d}"
        q = self.similarity
        lines = [
            f"{self.n_train} train / {self.n_test} test molecules",
            "",
            f"  fingerprint-identical to a training molecule   {pct(self.identical)}",
            f"    of which share a training structure exactly  {pct(self.stereo_twin)}",
            f"  near-duplicate (Tanimoto >= {NEAR})              {pct(self.near_duplicate)}",
            f"  scaffold also present in training              {pct(self.shared_scaffold)}",
            f"  genuinely novel (max Tanimoto < {NOVEL})         {pct(self.novel)}",
            "",
            "  nearest-neighbour similarity to training"
            f"   median {q.get('median', float('nan')):.3f}"
            f"  (p25 {q.get('p25', float('nan')):.3f}, p75 {q.get('p75', float('nan')):.3f})",
            f"  close relatives per test molecule             mean "
            f"{self.crowding.get('mean', 0):.2f}, max {self.crowding.get('max', 0)}"
            f" at Tanimoto >= {NEAR}",
            "",
            f"  VERDICT: {self.verdict()}",
        ]
        return "\n".join(lines)

    def verdict(self) -> str:
        if not self.n_test:
            return "empty test set"
        r = self.leak_rate
        if r == 0 and self.stereo_twin == 0:
            return "no fingerprint-level leakage found"
        if r == 0:
            return (f"no identical fingerprints, but {self.stereo_twin} test molecules share a "
                    "training structure exactly")
        if r < 0.01 and self.stereo_twin == 0:
            # a handful of exact fingerprint matches between genuinely different molecules is
            # the resolution limit of a hashed fingerprint, not a split that was built wrong
            return (f"effectively clean: {self.identical} of {self.n_test} test molecules "
                    f"({r * 100:.1f}%) collide with a training fingerprint, but none shares a "
                    "training structure; this is fingerprint resolution, not leakage")
        stereo = (f" {self.stereo_twin} of them are the same structure as a training molecule;"
                  if self.stereo_twin else "")
        severity = "badly leaking" if r >= 0.05 else "leaking"
        return (f"{severity}: {r * 100:.1f}% of the test set is fingerprint-identical to "
                f"training.{stereo} scores from this split are optimistic")


def audit_split(train_smiles, test_smiles, radius: int = 2, n_bits: int = 2048) -> AuditReport:
    """Measure how much of ``test_smiles`` the training set already contains.

    Returns an :class:`AuditReport`. Nothing here needs labels or a model: leakage is a property
    of the split itself, so it can be checked before anything is trained.
    """
    train_smiles = list(train_smiles)
    test_smiles = list(test_smiles)
    if not test_smiles:
        return AuditReport(len(train_smiles), 0, 0, 0, 0, 0, 0)

    train_fps = morgan_fps(train_smiles, radius, n_bits)
    test_fps = morgan_fps(test_smiles, radius, n_bits)

    sim = max_similarity(test_fps, train_fps)
    crowd = neighbour_counts(test_fps, train_fps, NEAR)

    train_flat = {flat_key(s) for s in train_smiles}
    train_scaffolds = {scaffold_key(s) for s in train_smiles}

    # Stereo twins are counted in full, not net of the identical ones. A stereoisomer IS
    # fingerprint-identical, so netting them off made this line read 0 on every real dataset;
    # reported in full it says what kind of leak the identical rows are.
    identical_mask = sim >= IDENTICAL
    stereo = sum(1 for s in test_smiles if flat_key(s) in train_flat)

    return AuditReport(
        n_train=len(train_smiles),
        n_test=len(test_smiles),
        identical=int(identical_mask.sum()),
        near_duplicate=int((sim >= NEAR).sum()),
        stereo_twin=int(stereo),
        shared_scaffold=sum(1 for s in test_smiles if scaffold_key(s) in train_scaffolds),
        novel=int((sim < NOVEL).sum()),
        similarity={"median": float(np.median(sim)),
                    "p25": float(np.percentile(sim, 25)),
                    "p75": float(np.percentile(sim, 75)),
                    "max": float(sim.max()), "min": float(sim.min())},
        crowding={"mean": float(crowd.mean()), "max": int(crowd.max()),
                  "median": float(np.median(crowd))},
    )

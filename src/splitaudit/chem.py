"""The chemistry-specific keys and fingerprints. Everything here needs RDKit."""

from __future__ import annotations

import numpy as np
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")

ACYCLIC = "<acyclic>"          # explicit label; an empty scaffold string would silently merge


def parse(smiles: str) -> Chem.Mol:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"RDKit could not parse: {smiles!r}")
    return mol


def scaffold_key(smiles: str, generic: bool = False) -> str:
    """Bemis-Murcko scaffold SMILES. Ring-free molecules get ACYCLIC rather than ``""``."""
    core = MurckoScaffold.GetScaffoldForMol(parse(smiles))
    if generic:
        core = MurckoScaffold.MakeScaffoldGeneric(core)
    return Chem.MolToSmiles(core) or ACYCLIC


def flat_key(smiles: str) -> str:
    """Canonical SMILES with stereochemistry removed.

    This is the key that makes stereoisomers one unit. ECFP fingerprints do not encode
    stereochemistry, so two molecules sharing a flat SMILES are indistinguishable to a
    fingerprint model, however different their scaffolds look to a scaffold splitter.
    """
    return Chem.MolToSmiles(parse(smiles), isomericSmiles=False)


def morgan_fps(smiles, radius: int = 2, n_bits: int = 2048,
               chirality: bool = False) -> list:
    """ECFP-like fingerprints as RDKit bit vectors, for fast bulk Tanimoto.

    ``chirality=False`` is plain ECFP: two enantiomers get identical bits, which is what a 2D
    fingerprint model actually sees. ``chirality=True`` adds the stereo tags, so enantiomers are
    distinguishable - the right setting when auditing a split for a model that reads 3D structure.
    """
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits,
                                                    includeChirality=chirality)
    return [gen.GetFingerprint(parse(s)) for s in smiles]


def stereo_key(smiles: str) -> str:
    """Canonical SMILES *keeping* stereochemistry: the identity key for a 3D-aware model."""
    return Chem.MolToSmiles(parse(smiles), isomericSmiles=True)


def max_similarity(query_fps, reference_fps) -> np.ndarray:
    """For each query, the highest Tanimoto similarity to any reference fingerprint."""
    if not reference_fps:
        return np.zeros(len(query_fps))
    return np.array([max(DataStructs.BulkTanimotoSimilarity(q, reference_fps))
                     for q in query_fps])


def neighbour_counts(query_fps, reference_fps, threshold: float) -> np.ndarray:
    """How many reference molecules sit within ``threshold`` of each query.

    The maximum is one order statistic and says nothing about how crowded a neighbourhood is;
    a molecule inside an intact analogue series is an easier test case than one with a single
    distant relative, even at the same maximum similarity.
    """
    if not reference_fps:
        return np.zeros(len(query_fps), dtype=int)
    return np.array([int(sum(s >= threshold
                             for s in DataStructs.BulkTanimotoSimilarity(q, reference_fps)))
                     for q in query_fps])

"""splitaudit: check a molecular train/test split for leakage, and make one that passes.

    from splitaudit import audit_split, grouped_split

    print(audit_split(train_smiles, test_smiles))
"""

from .audit import IDENTICAL, NEAR, NOVEL, AuditReport, audit_split
from .chem import flat_key, max_similarity, morgan_fps, scaffold_key
from .group import group_sizes, merge_keys
from .split import grouped_split, molecule_groups

__version__ = "0.1.0"
__all__ = ["audit_split", "AuditReport", "grouped_split", "molecule_groups", "merge_keys",
           "group_sizes", "scaffold_key", "flat_key", "morgan_fps", "max_similarity",
           "IDENTICAL", "NEAR", "NOVEL", "__version__"]

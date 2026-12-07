"""TOPSIS criteria: the features of the eight subcategory entropy modules (entropy.SUBCATEGORIES), with the
benefit/cost direction of each from that module (checked against both forecast files in inventory.py and the tests).

The earlier complete-case universe rule (coverage/build: only cities in every forecast cohort, 75 cities) was
removed; values and the city universe are now built in assemble.py, imputation.py and reliability.py, and the
decision matrices in analysis.matrix.
"""
from __future__ import annotations

import pandas as pd

from entropy import SUBCATEGORIES



def criteria() -> pd.DataFrame:
    """One row per criterion: module, subcategory, feature, direction (from the entropy modules)."""
    rows = [dict(module=name, subcategory=mod.SUBCATEGORY, feature=f, direction=d)
            for name, mod in SUBCATEGORIES.items() for f, d in mod.FEATURES.items()]
    c = pd.DataFrame(rows)
    if c.feature.duplicated().any():
        raise ValueError("a criterion belongs to two subcategories")
    return c

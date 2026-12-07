"""Shared paths and identifier helpers for the consolidated pipeline.

Only two source directories are used:
  abhi-entropy/  and  himcm-urban-structure-and-...-governance/  (called URBAN here).
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
ABHI = ROOT / "abhi-entropy"
URBAN = ROOT / ("himcm-urban-structure-and-transportation-youth-activities-and-youth-community-"
                "environmental-quality-city-investment-and-governance")
DATA = HERE / "data"
OUTPUTS = HERE / "outputs"
MASTER = DATA / "master_dataset.csv"

KEY = ["GEO_ID", "year"]


def normalize_geoid(series: pd.Series) -> pd.Series:
    """7-character Census place GEOID as text: strips a '1600000US' prefix or a float '.0',
    left-pads digit strings to 7. Never converts to integers, so leading zeros survive."""
    s = series.astype("string").str.strip()
    s = s.str.replace(r"^1600000US", "", regex=True).str.replace(r"\.0$", "", regex=True)
    return s.where(~s.str.fullmatch(r"\d{1,7}").fillna(False), s.str.zfill(7))


def rel(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


def load_master(path: Path = MASTER) -> pd.DataFrame:
    """Read the master dataset with GEO_ID and FIPS codes kept as text."""
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run `python consolidated/build_master_dataset.py` first")
    text_cols = {"GEO_ID": str, "state_fips": str, "county_fips": str, "cbsa_code": str, "all_counties": str}
    return pd.read_csv(path, dtype=text_cols, low_memory=False)

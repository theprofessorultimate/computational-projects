"""Inventory of every forecast file in the repository and the mapping of its metrics to TOPSIS criteria.

Forecast files found (searched the whole repository, excluding virtual environments and caches):

* consolidated/city_metric_forecasts_and_linear_models/all_city_metric_forecasts_2031_2036_2041.csv
  (Economic, Healthcare, Education, Safety; 22 metrics; abhi-entropy/city_metric_forecasts.ipynb)
* consolidated/city_metric_forecasts_and_linear_models/all_city_metric_linear_models.csv
  (the fitted OLS model behind each forecast above: intercept, slope, R^2, RMSE)
* <urban>/outputs/dynamic_topsis_city_metric_forecasts_2031_2041.csv
  (Environment, Youth, Transportation, City investment; 17 model metrics + youth sports participation;
  <urban>/22_forecast_city_metrics.py)
* <urban>/outputs/dynamic_topsis_city_metric_linear_models.csv  (models behind the urban forecasts)
* <urban>/outputs/dynamic_topsis_city_metric_forecast_coverage.csv  (coverage summary, no values)

Byte-identical copies of the first two files exist in abhi-entropy/city_metric_forecasts_and_linear_models/
and abhi-entropy/outputs/ (city_metric_*); they are recorded as duplicates and not read twice.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd

from common import ABHI, HERE, URBAN

CONSOLIDATED_DIR = HERE / "city_metric_forecasts_and_linear_models"
ABHI_FORECASTS = CONSOLIDATED_DIR / "all_city_metric_forecasts_2031_2036_2041.csv"
ABHI_MODELS = CONSOLIDATED_DIR / "all_city_metric_linear_models.csv"
URBAN_FORECASTS = URBAN / "outputs" / "dynamic_topsis_city_metric_forecasts_2031_2041.csv"
URBAN_MODELS = URBAN / "outputs" / "dynamic_topsis_city_metric_linear_models.csv"
URBAN_COVERAGE = URBAN / "outputs" / "dynamic_topsis_city_metric_forecast_coverage.csv"
DUPLICATE_COPIES = [
    ABHI / "city_metric_forecasts_and_linear_models" / "all_city_metric_forecasts_2031_2036_2041.csv",
    ABHI / "city_metric_forecasts_and_linear_models" / "all_city_metric_linear_models.csv",
    ABHI / "outputs" / "city_metric_forecasts_2031_2036_2041.csv",
    ABHI / "outputs" / "city_metric_linear_models.csv",
]
ABHI_COVERAGE = ABHI / "outputs" / "city_metric_forecast_coverage.csv"   # abhi coverage summary (no values)
# Outputs of the teammates' separate topsis/ model suite that are derived FROM forecasts (not metric forecasts):
DERIVED = {
    HERE.parent / "topsis" / "outputs" / "model_suite" / "projected_preference_scores.csv":
        "0-1 preference scores computed by the separate topsis/ suite from the urban forecasts (2026-2041); "
        "not raw metric values, so not usable as TOPSIS inputs; the underlying urban forecasts are used instead",
    HERE.parent / "topsis" / "outputs" / "model_suite" / "forecast_clipping_audit.csv":
        "clipping counts from the separate topsis/ suite; no values",
}
# Forecast metrics that exist in a forecast file but have no entropy weight function in consolidated/entropy.
NOT_INCORPORATED = {
    "yth_sports_team_entries_per_enrollment": (
        "No entropy weight function: it is not one of the 17 urban criteria in entropy.methods.URBAN_CRITERIA "
        "(the urban project kept it outside the complete-case TOPSIS panel because CRDC reports it in only four "
        "biennial waves). Adding it would require inventing a weight; flagged as an unresolved methodological issue."),
}


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def read_abhi_forecasts() -> pd.DataFrame:
    f = pd.read_csv(ABHI_FORECASTS, dtype={"geo_id": str})
    return f.assign(source_file=str(ABHI_FORECASTS.relative_to(HERE.parent)))


def read_urban_forecasts() -> pd.DataFrame:
    f = pd.read_csv(URBAN_FORECASTS, dtype={"geo_id": str}).rename(columns={"category": "subcategory"})
    return f.assign(source_file=str(URBAN_FORECASTS.relative_to(HERE.parent)))


def file_inventory() -> pd.DataFrame:
    """One row per forecast-related file (including duplicates)."""
    main = [(ABHI_FORECASTS, "forecasts", "geo_id"), (ABHI_MODELS, "linear models", "geo_id"),
            (URBAN_FORECASTS, "forecasts", "geo_id"), (URBAN_MODELS, "linear models", "geo_id"),
            (URBAN_COVERAGE, "coverage summary", None), (ABHI_COVERAGE, "coverage summary", None)]
    hashes = {_sha(p): p for p, *_ in main}
    rows = []
    for p, role, gid in main:
        d = pd.read_csv(p, dtype={"geo_id": str})
        years = sorted(d.year.unique()) if "year" in d.columns else []
        key = ["year", "geo_id", "feature"] if role == "forecasts" else (["geo_id", "feature"] if gid else None)
        rows.append(dict(file=str(p.relative_to(HERE.parent)), role=role, rows=len(d),
                         metrics=d.feature.nunique() if "feature" in d.columns else 0,
                         cities=d[gid].nunique() if gid else 0, years=";".join(map(str, years)),
                         model=_model_of(d), duplicate_keys=int(d.duplicated(key).sum()) if key else 0,
                         status="read" if role != "coverage summary" else "read for cross-check only",
                         duplicate_of=""))
    for p in DUPLICATE_COPIES:
        if p.exists():
            h = _sha(p)
            rows.append(dict(file=str(p.relative_to(HERE.parent)), role="copy", rows=sum(1 for _ in open(p)) - 1,
                             metrics=None, cities=None, years="", model="", duplicate_keys=None,
                             status="byte-identical duplicate, not read" if h in hashes else "NOT identical: inspect",
                             duplicate_of=str(hashes[h].relative_to(HERE.parent)) if h in hashes else ""))
    for p, why in DERIVED.items():
        if p.exists():
            rows.append(dict(file=str(p.relative_to(HERE.parent)), role="derived (other model)", rows=sum(1 for _ in open(p)) - 1,
                             metrics=None, cities=None, years="", model="", duplicate_keys=None, status=f"not read: {why}", duplicate_of=""))
    return pd.DataFrame(rows)


def _model_of(d: pd.DataFrame) -> str:
    if "forecast_status" in d.columns:
        return "per-city OLS linear time trend (" + "; ".join(sorted(d.forecast_status.unique())) + ")"
    if "annual_slope" in d.columns:
        return "per-city OLS linear time trend"
    return ""


def metric_inventory(crit: pd.DataFrame) -> pd.DataFrame:
    """One row per (forecast file, metric): coverage, years and the TOPSIS criterion it maps to."""
    rows = []
    for f in (read_abhi_forecasts(), read_urban_forecasts()):
        for feat, g in f.groupby("feature"):
            c = crit[crit.feature == feat]
            mapped = len(c) == 1
            rows.append(dict(source_file=g.source_file.iloc[0], feature=feat, file_subcategory=g.subcategory.iloc[0],
                             cities=g.geo_id.nunique(), years=";".join(map(str, sorted(g.year.unique()))),
                             direction_in_file=g.direction.iloc[0],
                             criterion_subcategory=c.subcategory.iloc[0] if mapped else "",
                             criterion_direction=c.direction.iloc[0] if mapped else "",
                             incorporated=mapped, reason="" if mapped else NOT_INCORPORATED.get(feat, "no matching criterion")))
    return pd.DataFrame(rows)

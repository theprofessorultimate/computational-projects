"""Forecasted criterion values for the target years.

Baseline (decision) year: 2026. Target years: 2031, 2036, 2041 (5, 10, 15 years ahead).
Historical data end in 2024; nothing is relabelled as 2026.

Sources
* Economic, Healthcare, Education, Safety (22 criteria): the existing forecast file
  city_metric_forecasts_and_linear_models/all_city_metric_forecasts_2031_2036_2041.csv
  (abhi-entropy/city_metric_forecasts.ipynb): one OLS time trend per city and criterion fitted on
  the subcategory's complete-case panel (2010-2024; Healthcare 2015-2024), extrapolated to each
  target year; `linear_forecast_domain_clipped` = max(0, raw), capped at 100 for percentages.
* Environment, Youth, Transportation, City investment (17 criteria): no forecasts existed. They are
  generated here with the SAME procedure (`linear_trend_forecasts`, a line-for-line port of the
  notebook), trained on each category's complete-case 2010-2024 panel from the master dataset.
  Equality with the existing file for the four forecast subcategories is checked in the tests.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from common import HERE
from entropy import methods

FORECAST_FILE = HERE / "city_metric_forecasts_and_linear_models" / "all_city_metric_forecasts_2031_2036_2041.csv"
BASELINE_YEAR = 2026
TARGET_YEARS = [2031, 2036, 2041]
URBAN_TRAINING = (2010, 2024)

# Units of the 17 urban criteria (consolidated/data/data_dictionary.csv; derived criterion per
# 12_entropy.py / 16_dynamic_topsis_weights.py).
URBAN_UNITS = {
    "clm_air_pm2_5_annual_98th_percentile_24_hour": "EPA trend statistic (units not recorded in source)",
    "clm_air_pm2_5_weighted_annual_mean": "EPA trend statistic (units not recorded in source)",
    "yth_high_school_enrollment_per_1000_residents": "per 1,000 residents",
    "yth_median_age": "years",
    "inv_library_spending_per_capita": "2024 USD per resident",
    "inv_parks_spending_per_capita": "2024 USD per resident",
    "inv_safety_spending_per_capita": "2024 USD per resident",
    "inv_total_spending_per_capita": "2024 USD per resident",
    "inv_transport_infrastructure_spending_per_capita": "2024 USD per resident",
}


def _is_percent(unit: str) -> bool:
    # The notebook caps units containing "%"; the urban dictionaries spell percentages "percent".
    return "%" in unit or unit == "percent"


def linear_trend_forecasts(panel: pd.DataFrame, subcategory: str, directions: dict, units: dict,
                           years=TARGET_YEARS) -> pd.DataFrame:
    """Port of abhi-entropy/city_metric_forecasts.ipynb. panel: geo_id, city, state, year, <features>."""
    rows = []
    for feature in directions:
        for geo_id, g in panel[["geo_id", "city", "state", "year", feature]].dropna(subset=[feature]).groupby("geo_id"):
            g = g.sort_values("year")
            yrs = g.year.to_numpy(float); vals = g[feature].to_numpy(float)
            if len(vals) < 2:
                continue
            x = yrs - yrs.min(); xbar = x.mean(); ybar = vals.mean()
            slope = float(np.sum((x - xbar) * (vals - ybar)) / np.sum((x - xbar) ** 2))
            intercept = float(ybar - slope * xbar); res = vals - (intercept + slope * x)
            sse = float(np.sum(res ** 2)); sst = float(np.sum((vals - ybar) ** 2))
            r2 = float(1 - sse / sst) if sst else (1.0 if sse == 0 else np.nan)
            rmse = float(np.sqrt(np.mean(res ** 2)))
            for year in years:
                raw = float(intercept + slope * (year - yrs.min())); clipped = max(0.0, raw)
                if _is_percent(units[feature]):
                    clipped = min(100.0, clipped)
                rows.append(dict(year=year, subcategory=subcategory, geo_id=geo_id, city=g.city.iloc[-1],
                                 state=g.state.iloc[-1], feature=feature, direction=directions[feature], unit=units[feature],
                                 linear_forecast_raw=raw, linear_forecast_domain_clipped=clipped, annual_slope=slope,
                                 in_sample_r2=r2, in_sample_rmse=rmse, training_first_year=int(yrs.min()),
                                 training_last_year=int(yrs.max()), forecast_status="provisional linear extrapolation"))
    return pd.DataFrame(rows)


def urban_forecasts(master: pd.DataFrame) -> pd.DataFrame:
    """Forecasts for the four urban categories from their complete-case 2010-2024 panels."""
    X = methods.urban_criteria_matrix(master)
    names = master.drop_duplicates("GEO_ID").set_index("GEO_ID")[["place_name", "state_abbr"]]
    dd = pd.read_csv(HERE / "data" / "data_dictionary.csv").set_index("variable").units
    out = []
    for cat in methods.URBAN_CATEGORIES:
        feats = [f for f, (c, _) in methods.URBAN_CRITERIA.items() if c == cat]
        wide = X[feats].unstack("year").reindex(columns=pd.MultiIndex.from_product([feats, range(URBAN_TRAINING[0], URBAN_TRAINING[1] + 1)]))
        complete = wide.index[wide.notna().all(axis=1)]
        panel = X.loc[X.index.get_level_values("GEO_ID").isin(complete), feats].reset_index()
        panel = panel.rename(columns={"GEO_ID": "geo_id"})
        panel["city"] = panel.geo_id.map(names.place_name); panel["state"] = panel.geo_id.map(names.state_abbr)
        units = {f: URBAN_UNITS.get(f, dd.get(f, "")) for f in feats}
        out.append(linear_trend_forecasts(panel, cat, {f: methods.URBAN_CRITERIA[f][1] for f in feats}, units))
    return pd.concat(out, ignore_index=True)


def all_forecasts(master: pd.DataFrame) -> pd.DataFrame:
    """Existing forecasts (4 subcategories) + generated urban forecasts (4 categories), one long table."""
    existing = pd.read_csv(FORECAST_FILE, dtype={"geo_id": str}).assign(forecast_source=FORECAST_FILE.name)
    urban = urban_forecasts(master).assign(forecast_source="generated: dynamic_topsis.forecasts.urban_forecasts")
    f = pd.concat([existing, urban], ignore_index=True)
    if f.duplicated(["year", "geo_id", "feature"]).any():
        raise ValueError("duplicate city-criterion-year forecasts")
    if set(f.year) != set(TARGET_YEARS):
        raise ValueError(f"forecast years {sorted(set(f.year))} != {TARGET_YEARS}")
    return f

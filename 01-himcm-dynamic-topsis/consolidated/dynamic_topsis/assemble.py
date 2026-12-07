"""City x criterion x year value table with provenance, for the full city universe.

Hierarchy for each (city, criterion, evaluation year), applied in order:

1. existing_forecast   value read from an existing forecast file (2031/2036/2041 only; no file has 2026).
2. model_generated     the existing per-city OLS trend (forecasts.linear_trend_forecasts, the port of the
                       forecast notebook, which a test shows reproduces both forecast files) fitted to the
                       city's own observations in the subcategory's training window and evaluated at the
                       year. Used for 2026 for every city, and for cities outside the forecast files' cohorts.
                       Eligibility: >= MIN_OBS observed years and the last one >= MIN_LAST_YEAR.
3. imputed             metric-specific, cross-validated imputation (imputation.py).
4. unresolved          missing, with the reason; never filled.

Training windows: the abhi subcategories use their entropy cohort window (entropy.methods.window_cohort; the
forecast notebook used the same window); the urban categories use 2010-2024 (forecasts.URBAN_TRAINING).
Values are clipped to the metric's domain exactly as both existing forecast scripts do (>= 0; <= 100 for
percentages); the unclipped value is kept for the plausibility audit.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from common import ABHI, HERE
from entropy import SUBCATEGORIES, methods

from . import forecasts as F
from . import inventory

EVAL_YEARS = [2026, 2031, 2036, 2041]
BASE_YEAR = EVAL_YEARS[0]                                   # time step t = 0
STEP_YEARS = list(range(BASE_YEAR, EVAL_YEARS[-1] + 1))      # t = 0, 1, ..., 15 (calendar year BASE_YEAR + t)
MIN_OBS = 5          # >= 3 residual degrees of freedom for the OLS trend; same minimum as the 9.5 backtest
MIN_LAST_YEAR = 2020  # the trend must include post-2019 data
SOURCE_GEO = {        # metrics whose source geography is coarser than the place (documented in the dictionaries)
    "clm_air_pm2_5_annual_98th_percentile_24_hour": "cbsa_code", "clm_air_pm2_5_weighted_annual_mean": "cbsa_code",
    "hlt_primary_care_per100k": "county_fips", "hlt_dentists_per100k": "county_fips",
    "hlt_mental_health_providers_per100k": "county_fips", "hlt_preventable_hosp_stays": "county_fips",
    "hlt_premature_death_ypll": "county_fips",
}


def city_names(master: pd.DataFrame) -> pd.DataFrame:
    cols = ["place_name", "state_abbr", "state_fips", "county_fips", "cbsa_code", "population"]
    n = master.sort_values("year").groupby("GEO_ID")[cols].last()      # last non-missing value of each column
    return n.rename_axis("geo_id").rename(columns={"place_name": "city", "state_abbr": "state"})


def training_panels(master: pd.DataFrame, crit: pd.DataFrame) -> dict:
    """subcategory -> dict(panel=long-wide panel of ALL cities in the training window, start, end, units)."""
    dd_abhi = pd.read_csv(ABHI / "outputs" / "data_dictionary.csv").set_index("feature").unit
    dd_urb = pd.read_csv(HERE / "data" / "data_dictionary.csv").set_index("variable").units
    names = city_names(master)
    out = {}
    for name, mod in SUBCATEGORIES.items():
        sub = mod.SUBCATEGORY
        feats = list(crit[crit.subcategory == sub].feature)
        if sub in methods.URBAN_CATEGORIES:
            start, end = F.URBAN_TRAINING
            X = methods.urban_criteria_matrix(master).reset_index().rename(columns={"GEO_ID": "geo_id"})
            panel = X[X.year.between(start, end)][["geo_id", "year"] + feats]
            units = {f: F.URBAN_UNITS.get(f, dd_urb.get(f, "")) for f in feats}
        else:
            sel = mod.cohort(master)
            start, end = sel["start"], sel["end"]
            panel = master[master.year.between(start, end)].rename(columns={"GEO_ID": "geo_id"})[["geo_id", "year"] + feats]
            units = {f: dd_abhi[f] for f in feats}
        panel = panel.assign(city=panel.geo_id.map(names.city), state=panel.geo_id.map(names.state))
        out[sub] = dict(panel=panel, start=start, end=end, units=units, features=feats)
    return out


def history_summary(panels: dict) -> pd.DataFrame:
    """Per (city, criterion): observed years in the training window, first/last year, eligibility."""
    rows = []
    for sub, p in panels.items():
        for f in p["features"]:
            obs = p["panel"][["geo_id", "year", f]].dropna().sort_values("year")
            g = obs.groupby("geo_id").year.agg(["count", "min", "max"])
            g["last_value"] = obs.groupby("geo_id")[f].last()
            g = g.rename(columns={"count": "n_obs", "min": "first_obs", "max": "last_obs"}).reset_index()
            rows.append(g.assign(subcategory=sub, feature=f, window=f"{p['start']}-{p['end']}"))
    h = pd.concat(rows, ignore_index=True)
    h["eligible_for_model"] = (h.n_obs >= MIN_OBS) & (h.last_obs >= MIN_LAST_YEAR)
    return h


def model_generated(panels: dict, hist: pd.DataFrame, crit: pd.DataFrame, years=EVAL_YEARS) -> pd.DataFrame:
    """Tier 2: the existing linear-trend procedure for every eligible (city, criterion)."""
    out = []
    ok = hist[hist.eligible_for_model]
    directions = crit.set_index("feature").direction
    for sub, p in panels.items():
        for f in p["features"]:
            cities = set(ok[ok.feature == f].geo_id)
            panel = p["panel"][p["panel"].geo_id.isin(cities)]
            out.append(F.linear_trend_forecasts(panel, sub, {f: directions[f]}, {f: p["units"][f]}, years=years))
    return pd.concat(out, ignore_index=True)


def existing_forecasts(crit: pd.DataFrame) -> pd.DataFrame:
    """Tier 1: both forecast files, restricted to model criteria (the sports metric is inventoried, not used)."""
    a = inventory.read_abhi_forecasts()
    u = inventory.read_urban_forecasts()
    cols = ["year", "geo_id", "feature", "linear_forecast_raw", "linear_forecast_domain_clipped", "source_file"]
    f = pd.concat([a[cols], u[cols]], ignore_index=True)
    f = f[f.feature.isin(crit.feature)]
    if f.duplicated(["year", "geo_id", "feature"]).any():
        raise ValueError("the same city-metric-year appears in two forecast files")
    return f


def value_table(master: pd.DataFrame, crit: pd.DataFrame, years=EVAL_YEARS) -> tuple[pd.DataFrame, dict]:
    """All cities x criteria x `years` (default EVAL_YEARS; STEP_YEARS for every time step) with value, raw value and
    provenance (no imputation yet). Each year's values depend only on that year, so adding years changes no other year."""
    panels = training_panels(master, crit)
    hist = history_summary(panels)
    gen = model_generated(panels, hist, crit, years=years)
    ex = existing_forecasts(crit)
    names = city_names(master)
    grid = pd.MultiIndex.from_product([list(years), sorted(names.index), list(crit.feature)], names=["year", "geo_id", "feature"])
    T = pd.DataFrame(index=grid).reset_index()
    T = T.merge(crit[["feature", "subcategory", "direction"]], on="feature", how="left")
    g = gen.rename(columns={"linear_forecast_raw": "gen_raw", "linear_forecast_domain_clipped": "gen_value"})
    T = T.merge(g[["year", "geo_id", "feature", "gen_raw", "gen_value", "in_sample_r2", "in_sample_rmse",
                   "training_first_year", "training_last_year", "unit"]], on=["year", "geo_id", "feature"], how="left")
    T = T.merge(ex.rename(columns={"linear_forecast_raw": "ex_raw", "linear_forecast_domain_clipped": "ex_value"}),
                on=["year", "geo_id", "feature"], how="left")
    T = T.merge(hist[["geo_id", "feature", "n_obs", "first_obs", "last_obs", "last_value", "window"]], on=["geo_id", "feature"], how="left")
    T["n_obs"] = T.n_obs.fillna(0).astype(int)
    # Consistency: where both exist, the regenerated value must equal the file value.
    both = T.ex_value.notna() & T.gen_value.notna()
    max_diff = float((T.ex_value - T.gen_value)[both].abs().max()) if both.any() else 0.0
    T["provenance"] = np.select([T.ex_value.notna(), T.gen_value.notna()], ["existing_forecast", "model_generated"], "missing")
    T["value"] = T.ex_value.fillna(T.gen_value)
    T["raw_value"] = T.ex_raw.fillna(T.gen_raw)
    T["source_file"] = T.source_file.fillna("").str.rsplit("/", n=1).str[-1]      # file name (full paths: forecast_file_inventory.csv)
    T["method"] = np.where(T.provenance != "missing", "ols_linear_trend", "")      # forecasts.linear_trend_forecasts
    T["source_variables"] = np.where(T.provenance != "missing", "own history " + T.window.fillna(""), "")
    T["uncertainty"] = T.in_sample_rmse
    T["missing_reason"] = ""
    miss = T.provenance == "missing"
    reason = np.where(T.n_obs == 0, "no observations in the source data", "insufficient history")
    T.loc[miss, "missing_reason"] = [
        (f"{r} ({'source covers ' + SOURCE_GEO[f].replace('_code', '').replace('_fips', '') + ' level; no value for this city' if f in SOURCE_GEO else 'place-level source has no value'})"
         if n == 0 else f"{r}: {n} observed year(s), last {int(lo) if lo == lo else 'none'} (needs >= {MIN_OBS}, last >= {MIN_LAST_YEAR})")
        for r, f, n, lo in zip(reason[miss], T.feature[miss], T.n_obs[miss], T.last_obs[miss])]
    T = T.drop(columns=["gen_raw", "gen_value", "ex_raw", "ex_value"])
    info = dict(panels={s: (p["start"], p["end"]) for s, p in panels.items()}, history=hist,
                file_vs_regenerated_max_abs_diff=max_diff, file_vs_regenerated_rows=int(both.sum()))
    return T, info

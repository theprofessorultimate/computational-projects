"""The two cohort/weighting procedures found in the source folders, plus descriptive entropy curves.

WINDOW method (abhi-entropy notebook, cells 38-50) - Economic, Healthcare, Education, Safety.
    For each subcategory separately: drop the later of any key-feature pair with |Spearman rho| > 0.9;
    choose the longest window of 10-15 years ending at the latest year in which every feature has
    >= 50 cities; keep only cities complete on every feature in every window year (dropping the
    feature that limits the window most while the window is < 10 years or < 50 cities); then compute
    entropy weights year by year on that fixed cohort.

SHARED-COHORT method (urban 12_entropy.py + 16_dynamic_topsis_weights.py) - Environment, Youth,
    Transportation, City investment. Seventeen criteria across the four categories; one city cohort
    shared by all four categories: "balanced_2010_2024" (complete on all 17 criteria in all 15 years)
    or "annual_complete_case" (complete on all 17 criteria in that year). Weights are then computed
    separately within each category and year. The cohort coupling across categories is part of the
    original design and is preserved.

Neither procedure is changed here; each subcategory module calls the one its source used.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import core

# ---------------------------------------------------------------------------------------------
# WINDOW method
# ---------------------------------------------------------------------------------------------
MIN_CITIES, MAX_YEARS, MIN_YEARS, RHO_FLAG = 50, 15, 10, 0.90


def _observed(master: pd.DataFrame, features: list[str]) -> dict:
    """feature -> DataFrame(GEO_ID x year) of booleans: value present."""
    out = {}
    for f in features:
        obs = master.loc[master[f].notna(), ["GEO_ID", "year"]]
        out[f] = pd.crosstab(obs.GEO_ID, obs.year).astype(bool)
    return out


def window_cohort(master: pd.DataFrame, features: list[str]) -> dict:
    """Reproduces the abhi-entropy window/cohort selection for ONE subcategory.

    features: the subcategory's key features in priority order. Returns
    dict(features, dropped, start, end, cities, decisions)."""
    universe = sorted(master.GEO_ID.unique())
    decisions = []
    sub = master[["GEO_ID", "year"] + features]
    sub = sub[sub[features].notna().any(axis=1)]
    rho = sub[features].corr(method="spearman")
    dropped = []
    for i, a in enumerate(features):
        for b in features[i + 1:]:
            if abs(rho.loc[a, b]) > RHO_FLAG and a not in dropped and b not in dropped:
                dropped.append(b)
                decisions.append(f"|rho({a},{b})|={abs(rho.loc[a, b]):.3f} > {RHO_FLAG}: dropped {b}")
    feats = [f for f in features if f not in dropped]
    obs = _observed(master, feats)

    def complete(fs, start, end):
        ok = pd.Series(True, index=universe)
        for f in fs:
            o = obs[f].reindex(index=universe, fill_value=False)
            for y in range(start, end + 1):
                ok &= o[y] if y in o.columns else False
        return ok[ok].index

    def latest_end(fs):
        return min(max(y for y in obs[f].columns if obs[f][y].sum() >= MIN_CITIES) for f in fs)

    def best_window(fs):
        end = latest_end(fs)
        for length in range(MAX_YEARS, MIN_YEARS - 1, -1):
            start = end - length + 1
            n = len(complete(fs, start, end))
            if n >= MIN_CITIES:
                return start, end, n
        return end - MIN_YEARS + 1, end, len(complete(fs, end - MIN_YEARS + 1, end))

    start, end, n = best_window(feats)
    while (end - start + 1 < MIN_YEARS or n < MIN_CITIES) and len(feats) > 2:
        trial = {f: best_window([x for x in feats if x != f]) for f in feats}
        f_drop = max(trial, key=lambda f: (trial[f][1] - trial[f][0], trial[f][2]))
        feats.remove(f_drop)
        dropped.append(f_drop)
        decisions.append(f"dropped {f_drop}: it limited the panel below {MIN_YEARS} years or {MIN_CITIES} cities")
        start, end, n = best_window(feats)
    return dict(features=feats, dropped=dropped, start=start, end=end,
                cities=list(complete(feats, start, end)), decisions=decisions)


def window_entropy_weights(master: pd.DataFrame, subcategory: str, features: dict, *, start=None, end=None,
                           cities=None) -> pd.DataFrame:
    """Year-by-year entropy weights for one WINDOW-method subcategory.

    features: ordered {feature: direction} of key features. By default the window and cohort are
    selected with window_cohort(); pass start/end/cities to evaluate a different period or cohort
    (e.g. future years once data exist). Returns the standard long weight table."""
    sel = window_cohort(master, list(features))
    start = sel["start"] if start is None else start
    end = sel["end"] if end is None else end
    cities = sel["cities"] if cities is None else cities
    feats = sel["features"]
    m = master[master.GEO_ID.isin(cities) & master.year.between(start, end)].set_index(["GEO_ID", "year"])[feats]
    rows = []
    for year, X in m.groupby(level="year"):
        if X.isna().any().any():
            raise ValueError(f"{subcategory} {year}: cohort is not complete")
        w = core.entropy_weights_one_year(X.droplevel("year"), {f: features[f] for f in feats},
                                          cost_form="one_minus", clip_entropy=False, all_zero_divergence="error")
        rows.append(w.assign(year=int(year), n_cities=len(X)))
    out = pd.concat(rows, ignore_index=True)
    out.insert(0, "subcategory", subcategory)
    out["method"] = "window"
    out["sample_mode"] = f"window_{start}_{end}"
    return _standard(out)


# ---------------------------------------------------------------------------------------------
# SHARED-COHORT method (urban)
# ---------------------------------------------------------------------------------------------
URBAN_YEARS = list(range(2010, 2025))
URBAN_CATEGORIES = ["Environment", "Youth", "Transportation", "City investment"]
# The 17 TOPSIS criteria of 12_entropy.py (TOPSIS_FEATURES); directions are the user-selected
# rules of 16_dynamic_topsis_weights.py.
URBAN_CRITERIA = {
    "clm_air_pm2_5_annual_98th_percentile_24_hour": ("Environment", "COST"),
    "clm_air_pm2_5_weighted_annual_mean": ("Environment", "COST"),
    "yth_child_poverty_pct": ("Youth", "COST"),
    "yth_high_school_enrollment_per_1000_residents": ("Youth", "BENEFIT"),
    "yth_households_children_pct": ("Youth", "BENEFIT"),
    "yth_median_age": ("Youth", "COST"),
    "yth_share_10_19_pct": ("Youth", "BENEFIT"),
    "yth_share_15_19_pct": ("Youth", "BENEFIT"),
    "trn_commute_bike_pct": ("Transportation", "BENEFIT"),
    "trn_commute_transit_pct": ("Transportation", "BENEFIT"),
    "trn_commute_walk_pct": ("Transportation", "BENEFIT"),
    "trn_households_no_vehicle_pct": ("Transportation", "COST"),
    "inv_library_spending_per_capita": ("City investment", "BENEFIT"),
    "inv_parks_spending_per_capita": ("City investment", "BENEFIT"),
    "inv_safety_spending_per_capita": ("City investment", "BENEFIT"),
    "inv_total_spending_per_capita": ("City investment", "BENEFIT"),
    "inv_transport_infrastructure_spending_per_capita": ("City investment", "BENEFIT"),
}
MIN_BALANCED_CITIES, N_BINS = 10, 5


def urban_criteria_matrix(master: pd.DataFrame) -> pd.DataFrame:
    """(GEO_ID, year) x 17 criteria for 2010-2024. High-school enrollment becomes enrollment per
    1,000 ACS residents (12_entropy.py / 16_dynamic_topsis_weights.py)."""
    m = master[master.year.isin(URBAN_YEARS)].set_index(["GEO_ID", "year"])
    X = m.reindex(columns=[c for c in URBAN_CRITERIA if c in m.columns]).copy()
    X["yth_high_school_enrollment_per_1000_residents"] = m["yth_high_school_enrollment"] / m["population"] * 1000
    X = X[list(URBAN_CRITERIA)]
    # Only city-years with at least one observed criterion, like the long source panels.
    return X[X.notna().any(axis=1)]


def urban_shared_cohort(matrix: pd.DataFrame, mode: str = "balanced_2010_2024") -> dict:
    """year -> sorted GEO_IDs, shared by all four categories (16_dynamic_topsis_weights.py)."""
    if mode == "balanced_2010_2024":
        full = matrix.reindex(pd.MultiIndex.from_product(
            [sorted(matrix.index.get_level_values("GEO_ID").unique()), URBAN_YEARS], names=["GEO_ID", "year"]))
        counts = full.dropna().groupby(level="GEO_ID").size()
        ids = sorted(counts[counts == len(URBAN_YEARS)].index.astype(str))
        return {y: ids for y in URBAN_YEARS}
    if mode == "annual_complete_case":
        return {y: sorted(matrix.xs(y, level="year").dropna(how="any").index.astype(str)) for y in URBAN_YEARS}
    raise ValueError(f"unknown sample mode {mode!r}")


def urban_eligible_criteria(matrix: pd.DataFrame) -> dict:
    """12_entropy.py eligibility: >= 10 shared balanced cities and >= 2 nonzero-width pooled bins."""
    ids = urban_shared_cohort(matrix)[URBAN_YEARS[0]]
    out = {}
    for f in URBAN_CRITERIA:
        bal = matrix[f].unstack("year").reindex(index=ids, columns=URBAN_YEARS)
        out[f] = len(bal) >= MIN_BALANCED_CITIES and core.quantile_edges(bal.to_numpy().ravel(), N_BINS) is not None
    return out


def shared_cohort_entropy_weights(master: pd.DataFrame, category: str, mode: str = "balanced_2010_2024") -> pd.DataFrame:
    """Year-by-year entropy weights for one urban category (16_dynamic_topsis_weights.py)."""
    X = urban_criteria_matrix(master)
    elig = urban_eligible_criteria(X)
    feats = sorted(f for f, (c, _) in URBAN_CRITERIA.items() if c == category and elig[f])
    directions = {f: URBAN_CRITERIA[f][1] for f in feats}
    cohort = urban_shared_cohort(X[[f for f in URBAN_CRITERIA if elig[f]]], mode)
    rows = []
    for year in URBAN_YEARS:
        ids = cohort[year]
        raw = X.xs(year, level="year").reindex(index=ids, columns=feats)
        w = core.entropy_weights_one_year(raw, directions, cost_form="reflect", clip_entropy=True,
                                          all_zero_divergence="equal")
        rows.append(w.assign(year=year, n_cities=len(ids)))
    out = pd.concat(rows, ignore_index=True)
    out.insert(0, "subcategory", category)
    out["method"] = "shared_cohort"
    out["sample_mode"] = mode
    return _standard(out)


STANDARD_COLUMNS = ["subcategory", "method", "sample_mode", "year", "feature", "direction", "n_cities",
                    "min_value", "max_value", "constant", "entropy", "divergence", "weight"]


def _standard(df: pd.DataFrame) -> pd.DataFrame:
    return df[STANDARD_COLUMNS].sort_values(["year", "feature"]).reset_index(drop=True)


def category_entropy(weights: pd.DataFrame) -> pd.DataFrame:
    """17_historical_shannon_entropy.py: unweighted mean of normalized entropy per category-year."""
    g = weights.groupby(["subcategory", "sample_mode", "year"])
    return g.agg(shannon_entropy_normalized=("entropy", "mean"), indicators=("feature", "nunique"),
                 cities=("n_cities", "first")).reset_index()


# ---------------------------------------------------------------------------------------------
# Descriptive binned entropy curves (urban)
# ---------------------------------------------------------------------------------------------
CURVE_COLUMNS = ["curve", "subcategory", "feature", "mode", "year", "entropy_normalized", "entropy_nats",
                 "cities", "bins", "bin_edges"]


def binned_entropy_curves(master: pd.DataFrame, category: str) -> pd.DataFrame:
    """12_entropy.py: fixed pooled quintile bins per criterion on the shared balanced cohort."""
    import json
    X = urban_criteria_matrix(master)
    ids = urban_shared_cohort(X)[URBAN_YEARS[0]]
    rows = []
    for f in sorted(f for f, (c, _) in URBAN_CRITERIA.items() if c == category):
        bal = X[f].unstack("year").reindex(index=ids, columns=URBAN_YEARS)
        if len(bal) < MIN_BALANCED_CITIES:
            continue
        edges = core.quantile_edges(bal.to_numpy().ravel(), N_BINS)
        if edges is None:
            continue
        for y in URBAN_YEARS:
            h = core.binned_entropy(bal[y].to_numpy(), edges)
            rows.append(dict(curve="binned_balanced_2010_2024", subcategory=category, feature=f, mode="",
                             year=y, entropy_normalized=h, entropy_nats=h * np.log(len(edges) - 1),
                             cities=len(bal), bins=len(edges) - 1, bin_edges=json.dumps(edges.tolist())))
    return pd.DataFrame(rows, columns=CURVE_COLUMNS)


INVESTMENT_FEATURES = ["inv_library_spending_per_capita", "inv_parks_spending_per_capita", "inv_safety_spending_per_capita",
                       "inv_total_spending_per_capita", "inv_transport_infrastructure_spending_per_capita",
                       "inv_youth_education_spending_per_capita"]


def investment_zero_bin_curves(master: pd.DataFrame, mode: str = "zeros_as_reported") -> pd.DataFrame:
    """14_investment_entropy.run_mode: per-feature balanced cohort, pooled positive-value quintiles,
    zeros in their own bin ("zeros_as_reported") or treated as missing ("zeros_missing")."""
    import json
    rows = []
    m = master[master.year.isin(URBAN_YEARS)]
    for f in sorted(INVESTMENT_FEATURES):
        matrix = m.pivot(index="GEO_ID", columns="year", values=f).reindex(columns=URBAN_YEARS)
        matrix = matrix[matrix.notna().any(axis=1)]
        if mode == "zeros_missing":
            matrix = matrix.mask(matrix == 0)
        bal = matrix.dropna(axis=0, how="any")
        if len(bal) < MIN_BALANCED_CITIES:
            continue
        pooled = bal.to_numpy(dtype=float).ravel()
        has_zero = bool(mode == "zeros_as_reported" and np.any(pooled == 0))
        positive = pooled[pooled > 0] if has_zero else pooled
        if not len(positive) or np.unique(positive).size < 2:
            continue
        edges = core.quantile_edges(positive, N_BINS)
        if edges is None:
            continue
        bins = len(edges) - 1 + int(has_zero)
        for y in URBAN_YEARS:
            h, _ = core.binned_entropy_zero_bin(bal[y].to_numpy(dtype=float), edges, has_zero)
            rows.append(dict(curve="investment_zero_bin", subcategory="City investment", feature=f, mode=mode, year=y,
                             entropy_normalized=h, entropy_nats=h * np.log(bins), cities=len(bal), bins=bins,
                             bin_edges=json.dumps(edges.tolist())))
    return pd.DataFrame(rows, columns=CURVE_COLUMNS)


def youth_sports_wave_curve(master: pd.DataFrame, waves=(2015, 2017, 2021, 2024)) -> pd.DataFrame:
    """15_historical_youth_sports.py: four-wave curve, balanced cities, pooled quintile bins."""
    import json
    f = "yth_sports_team_entries_per_enrollment"
    matrix = master.pivot(index="GEO_ID", columns="year", values=f).reindex(columns=list(waves))
    bal = matrix.dropna(how="any")
    if len(bal) < MIN_BALANCED_CITIES or bal.to_numpy().min() == bal.to_numpy().max():
        return pd.DataFrame(columns=CURVE_COLUMNS)
    edges = core.quantile_edges(bal.to_numpy(dtype=float).ravel(), N_BINS)
    if edges is None:
        return pd.DataFrame(columns=CURVE_COLUMNS)
    rows = [dict(curve="youth_sports_by_wave", subcategory="Youth", feature=f, mode="four_wave_approximate_comparable",
                 year=y, entropy_normalized=(h := core.binned_entropy(bal[y].to_numpy(), edges)),
                 entropy_nats=h * np.log(len(edges) - 1), cities=len(bal), bins=len(edges) - 1,
                 bin_edges=json.dumps(edges.tolist())) for y in waves]
    return pd.DataFrame(rows, columns=CURVE_COLUMNS)


# 12_entropy_2024.py reads these panels only (not the air-quality panel).
SNAPSHOT_FEATURES = {
    "Environment": ["clm_annual_mean_precip_mm_day", "clm_annual_mean_temp_c", "clm_annual_mean_tmax_c",
                    "clm_annual_mean_tmin_c", "clm_wet_day_share_pct"],
    "Transportation": ["trn_commute_bike_pct", "trn_commute_transit_pct", "trn_commute_walk_pct",
                       "trn_households_no_vehicle_pct", "trn_traffic_fatalities_per_100k", "trn_youth_fatalities_per_100k_15_19"],
    "Youth": ["yth_child_poverty_pct", "yth_high_school_enrollment", "yth_households_children_pct", "yth_median_age",
              "yth_population_10_19", "yth_population_15_19", "yth_share_10_19_pct", "yth_share_15_19_pct",
              "yth_sports_team_entries_per_enrollment"],
    "City investment": INVESTMENT_FEATURES,
}


def snapshot_entropy(master: pd.DataFrame, category: str, year: int = 2024) -> pd.DataFrame:
    """12_entropy_2024.py: one year, observed cities only, bins from that year's values."""
    import json
    rows = []
    m = master[master.year == year]
    for f in sorted(SNAPSHOT_FEATURES[category]):
        v = m[f].dropna().to_numpy(dtype=float)
        if len(v) < MIN_BALANCED_CITIES:
            continue
        edges = core.quantile_edges(v, N_BINS)
        if edges is None:
            continue
        h = core.binned_entropy(v, edges)
        rows.append(dict(curve=f"snapshot_{year}", subcategory=category, feature=f, mode="", year=year,
                         entropy_normalized=h, entropy_nats=h * np.log(len(edges) - 1), cities=len(v),
                         bins=len(edges) - 1, bin_edges=json.dumps(edges.tolist())))
    return pd.DataFrame(rows, columns=CURVE_COLUMNS)

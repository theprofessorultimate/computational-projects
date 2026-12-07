"""Comparisons across the four evaluation years, decomposition of rank changes, and the missing-data,
threshold and weighting sensitivity analyses.

Decomposition (target year t versus the 2026 baseline, same city universe):
    actual          C(X_t,    W_t)
    forecasts only  C(X_t,    W_2026)   -> change due to the cities' forecasted metrics
    weights only    C(X_2026, W_t)      -> change due to the time-dependent entropy weights
    interaction     rank change(actual) - rank change(forecasts only) - rank change(weights only)

Weights: every TOPSIS run here uses entropy weights recomputed from the decision matrix being ranked
(weighting.step_weights; `ranked`), so alternative city sets, imputations and Monte Carlo draws get their own weights.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from . import reliability, weighting
from .topsis import topsis

SEED = 20261116


def matrix(T: pd.DataFrame, crit: pd.DataFrame, cities: list[str], year: int) -> pd.DataFrame:
    X = T[(T.year == year) & T.geo_id.isin(cities)].pivot(index="geo_id", columns="feature", values="value")
    X = X.reindex(index=sorted(cities), columns=list(crit.feature))
    if X.isna().any().any():
        raise ValueError(f"{year}: decision matrix has missing values")
    return X


def ranked(X: pd.DataFrame, crit: pd.DataFrame, directions: pd.Series) -> dict:
    """TOPSIS of X with the entropy weights recomputed from X itself."""
    return topsis(X, weighting.effective(weighting.step_weights(X, crit)), directions)


def closeness_np(X: np.ndarray, w: np.ndarray, benefit: np.ndarray) -> np.ndarray:
    """Vectorized TOPSIS closeness for a stack of matrices X (..., cities, criteria)."""
    n = np.sqrt((X ** 2).sum(-2, keepdims=True))
    R = np.divide(X, n, out=np.zeros_like(X), where=n > 0)
    V = R * w
    a_pos = np.where(benefit, V.max(-2, keepdims=True), V.min(-2, keepdims=True))
    a_neg = np.where(benefit, V.min(-2, keepdims=True), V.max(-2, keepdims=True))
    dp = np.sqrt(((V - a_pos) ** 2).sum(-1)); dn = np.sqrt(((V - a_neg) ** 2).sum(-1))
    s = dp + dn
    return np.where(s > 0, dn / np.where(s > 0, s, 1), 0.5)


def ranks(c: np.ndarray) -> np.ndarray:
    return (c[..., None, :] > c[..., :, None]).sum(-1) + 1


def rank_table(results: dict, names: pd.DataFrame) -> pd.DataFrame:
    years = sorted(results)
    t = pd.DataFrame({f"rank_{y}": results[y]["scores"]["rank"] for y in years})
    for y in years:
        t[f"score_{y}"] = results[y]["scores"].closeness
    for a, b in zip(years[:-1], years[1:]):
        t[f"change_{a}_{b}"] = t[f"rank_{a}"] - t[f"rank_{b}"]          # positive = improved
    t[f"change_{years[0]}_{years[-1]}"] = t[f"rank_{years[0]}"] - t[f"rank_{years[-1]}"]
    return names[["city", "state"]].join(t, how="right").sort_values(f"rank_{years[0]}")


def decomposition(X: dict, W: dict, directions: pd.Series, base: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, city_rows = [], []
    r0 = topsis(X[base], W[base], directions)["scores"]["rank"]
    for y in sorted(X):
        if y == base:
            continue
        sc = {lab: topsis(Xm, Wv, directions)["scores"] for lab, Xm, Wv in
              [("actual", X[y], W[y]), ("forecasts_only", X[y], W[base]), ("weights_only", X[base], W[y])]}
        for lab, s in sc.items():
            rows.append(dict(target_year=y, scenario=lab, winner=s.index[0], winner_score=s.closeness.iloc[0],
                             spearman_vs_base=spearmanr(r0, s["rank"].reindex(r0.index)).statistic))
        d = pd.DataFrame({"total": r0 - sc["actual"]["rank"].reindex(r0.index),
                          "forecasts": r0 - sc["forecasts_only"]["rank"].reindex(r0.index),
                          "weights": r0 - sc["weights_only"]["rank"].reindex(r0.index)})
        d["interaction"] = d.total - d.forecasts - d.weights
        city_rows.append(d.assign(target_year=y).rename_axis("geo_id").reset_index())
    return pd.DataFrame(rows), pd.concat(city_rows, ignore_index=True)


def threshold_comparison(q: pd.DataFrame, T: pd.DataFrame, crit: pd.DataFrame, directions: pd.Series,
                         years: list[int]) -> tuple[pd.DataFrame, float]:
    """Coverage and stability of the primary cities' order for each candidate threshold.

    Selection rule (fixed before looking at winners): the threshold with the largest coverage among those
    keeping the primary cities' relative order (Spearman vs. the complete-case ranking) >= 0.99 in every
    year; ties go to the SMALLER threshold. Each candidate universe is ranked with weights recomputed from its own matrix.
    """
    prim = reliability.universe(reliability.classify(q, 0.0), ("primary",))
    base = {y: ranked(matrix(T, crit, prim, y), crit, directions)["scores"]["rank"] for y in years}
    rows = []
    for th in reliability.THRESHOLD_CANDIDATES:
        c = reliability.classify(q, th)
        U = reliability.universe(c)
        for y in years:
            s = ranked(matrix(T, crit, U, y), crit, directions)["scores"]
            sub = s.loc[prim, "rank"]
            rows.append(dict(threshold=th, year=y, ranked=len(U), ranked_with_imputation=int((c.reliability_class == "ranked_with_imputation").sum()),
                             spearman_primary_order=spearmanr(base[y].loc[prim], sub).statistic,
                             top10_overlap_with_complete_case=len(set(s.index[:10]) & set(base[y].sort_values().index[:10])),
                             winner=s.index[0], winner_is_imputed=s.index[0] not in prim))
    t = pd.DataFrame(rows)
    ok = t.groupby("threshold").agg(ranked=("ranked", "first"), min_rho=("spearman_primary_order", "min"))
    ok = ok[ok.min_rho >= 0.99]
    chosen = float(ok[ok.ranked == ok.ranked.max()].index.min()) if len(ok) else 0.0
    return t, chosen


def imputation_monte_carlo(T: pd.DataFrame, crit: pd.DataFrame, cities: list[str], years: list[int],
                           pct: set, n: int = 500) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Redraw every imputed value from N(imputed, CV RMSE^2) (clipped to the domain), recompute the entropy weights
    from each redrawn matrix and re-rank."""
    rng = np.random.default_rng(SEED)
    benefit = (crit.direction == "BENEFIT").to_numpy()
    summ, city = [], []
    for y in years:
        X = matrix(T, crit, cities, y)
        Ty = T[(T.year == y) & T.geo_id.isin(cities) & (T.provenance == "imputed")]
        ii = X.index.get_indexer(Ty.geo_id); jj = X.columns.get_indexer(Ty.feature)
        draws = np.repeat(X.to_numpy()[None], n, axis=0)
        noise = rng.standard_normal((n, len(Ty))) * Ty.uncertainty.to_numpy()
        vals = np.maximum(Ty.value.to_numpy() + noise, 0)
        vals = np.where(Ty.feature.isin(pct).to_numpy(), np.minimum(vals, 100), vals)
        draws[:, ii, jj] = vals
        w = weighting.entropy_weights_np(draws, crit)["effective_weight"][:, None, :]
        C = closeness_np(draws, w, benefit)
        R = ranks(C)
        base = ranked(X, crit, crit.set_index("feature").direction)["scores"]
        top = base.index[0]
        win = pd.Series(X.index[C.argmax(1)]).value_counts() / n
        summ.append(dict(year=y, draws=n, imputed_values=len(Ty), baseline_winner=top,
                         p_baseline_winner_stays_first=float(win.get(top, 0.0)),
                         most_frequent_alternative=win.drop(top, errors="ignore").index[0] if len(win.drop(top, errors="ignore")) else "",
                         p_alternative=float(win.drop(top, errors="ignore").iloc[0]) if len(win.drop(top, errors="ignore")) else 0.0,
                         median_rank_interval_width=float(np.median(np.percentile(R, 95, 0) - np.percentile(R, 5, 0)))))
        city.append(pd.DataFrame({"year": y, "geo_id": X.index, "rank": base["rank"].reindex(X.index).to_numpy(),
                                  "rank_p05": np.percentile(R, 5, 0), "rank_p95": np.percentile(R, 95, 0),
                                  "p_first": (R == 1).mean(0)}))
    return pd.DataFrame(summ), pd.concat(city, ignore_index=True)


def compare(main: dict, alt: dict, label: str) -> list[dict]:
    rows = []
    for y in sorted(main):
        m, a = main[y], alt[y]
        common = m.index.intersection(a.index)
        rows.append(dict(scenario=label, year=y, cities=len(a), winner=a.index[0], winner_score=a.closeness.iloc[0],
                         same_winner=a.index[0] == m.index[0],
                         spearman_vs_primary=spearmanr(m.loc[common, "rank"], a.loc[common, "rank"]).statistic,
                         top10_overlap=len(set(m.index[:10]) & set(a.index[:10])),
                         top25_overlap=len(set(m.index[:25]) & set(a.index[:25]))))
    return rows


def shift_imputed(T: pd.DataFrame, k: float, pct: set) -> pd.DataFrame:
    """Move every imputed value k CV-RMSEs toward the favourable (+) or unfavourable (-) side."""
    T = T.copy()
    i = T.provenance == "imputed"
    sign = np.where(T.direction == "BENEFIT", 1.0, -1.0)
    v = (T.value + k * sign * T.uncertainty.fillna(0)).clip(lower=0)
    v = v.where(~T.feature.isin(pct), v.clip(upper=100))
    T.loc[i, "value"] = v[i]
    return T


def forecast_validation(T: pd.DataFrame, crit: pd.DataFrame, pct: set) -> pd.DataFrame:
    """Per criterion: fit quality and plausibility checks of the forecast/model values (not imputed ones)."""
    rows = []
    sd = T[T.provenance.isin(["existing_forecast", "model_generated"])].groupby(["feature", "year"]).value.std()
    for f, d in T[T.provenance.isin(["existing_forecast", "model_generated"])].groupby("feature"):
        d41 = d[d.year == 2041]; d26 = d[d.year == 2026]
        pos = d41.last_value > 0
        ratio = d41.value[pos] / d41.last_value[pos]
        rows.append(dict(feature=f, subcategory=d.subcategory.iloc[0], unit=d.unit.dropna().iloc[0] if d.unit.notna().any() else "",
                         units_consistent=d.unit.dropna().nunique() <= 1,
                         series=d.geo_id.nunique(), median_in_sample_r2=d26.in_sample_r2.median(),
                         share_r2_below_0_5=float((d26.in_sample_r2 < 0.5).mean()),
                         median_in_sample_rmse=d26.in_sample_rmse.median(),
                         raw_below_zero_2041=int((d41.raw_value < 0).sum()),
                         raw_above_100_2041=int(((d41.raw_value > 100) & (f in pct)).sum()),
                         clipped_2031=int((d[d.year == 2031].raw_value != d[d.year == 2031].value).sum()),
                         clipped_2041=int((d41.raw_value != d41.value).sum()),
                         growth_over_3x_or_under_third_2041=int(((ratio > 3) | (ratio < 1 / 3)).sum()),
                         jump_2024_to_2026_over_1sd=int(((d26.value - d26.last_value).abs() > sd[(f, 2026)]).sum())))
    return pd.DataFrame(rows).set_index("feature").loc[[f for f in crit.feature if f in set(T.feature)]].reset_index()

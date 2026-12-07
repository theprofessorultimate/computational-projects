#!/usr/bin/env python3
"""Dynamic TOPSIS for every time step t = 0..15 (2026-2041) over the full city universe; reported for 2026 (current),
2031, 2036 and 2041 (t = 5, 10, 15).

    python consolidated/dynamic_topsis/run.py

Pipeline: value table with provenance for every time step (assemble; each criterion's per-city regression equation
evaluated at year 2026 + t) -> cross-validated imputation (imputation) -> entropy weights recomputed from scratch on
each step's decision matrix X(t) (weighting.step_weights) -> reliability classes and threshold choice (reliability,
analysis.threshold_comparison), iterated with the weights until the ranked universe is stable -> TOPSIS per step on
one common city universe -> comparisons, decomposition and sensitivity analyses.

Writes consolidated/results/: DYNAMIC_TOPSIS_RESULTS.md, rankings_<year>.csv, unranked_cities.csv,
decision_matrices.csv, weights_by_year.csv, ideal_solutions.csv, rank_changes.csv and data_quality/*.csv.
The per-step weight table and the projection audit are printed, not saved.
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import HERE, load_master  # noqa: E402
from dynamic_topsis import analysis, assemble, decision_matrix, imputation, inventory, reliability, weighting  # noqa: E402
from dynamic_topsis import forecasts as F  # noqa: E402
from dynamic_topsis.report import write_report  # noqa: E402
from dynamic_topsis.topsis import topsis  # noqa: E402

RESULTS = HERE / "results"
QUALITY = RESULTS / "data_quality"
YEARS = assemble.EVAL_YEARS
STEPS = assemble.STEP_YEARS
N_MC = 500
MAX_UNIVERSE_ITERATIONS = 10


def run(write: bool = True, n_mc: int = N_MC, verbose: bool | None = None) -> dict:
    verbose = write if verbose is None else verbose
    master = load_master()
    crit = decision_matrix.criteria()
    names = assemble.city_names(master)
    directions = crit.set_index("feature").direction

    T0_steps, info = assemble.value_table(master, crit, years=STEPS)
    T0 = T0_steps[T0_steps.year.isin(YEARS)].reset_index(drop=True)
    pct = {f for f, u in T0.dropna(subset=["unit"]).groupby("feature").unit.first().items() if F._is_percent(u)}
    T, imp_audit = imputation.impute(T0, names, pct)
    Tm, _ = imputation.impute(T0_steps[~T0_steps.year.isin(YEARS)].reset_index(drop=True), names, pct, accepted=imp_audit)
    T_steps = pd.concat([T, Tm], ignore_index=True)

    # --- weights <-> ranked universe: the weights come from the ranked cities' matrices, and the universe rule uses
    # the weights (imputed weight share), so the two are iterated from "every city without an unresolved criterion".
    U = sorted(set(T.geo_id) - set(T[T.provenance == "unresolved"].geo_id))
    for iteration in range(1, MAX_UNIVERSE_ITERATIONS + 1):
        wt = {y: weighting.step_weights(analysis.matrix(T, crit, U, y), crit) for y in YEARS}
        q = reliability.city_year_quality(T, wt, imp_audit)
        thresholds, chosen = analysis.threshold_comparison(q, T, crit, directions, YEARS)
        classes = reliability.classify(q, chosen)
        U_next = reliability.universe(classes)
        if U_next == U:
            break
        U = U_next
    else:
        warnings.warn(f"ranked universe did not stabilise in {MAX_UNIVERSE_ITERATIONS} iterations; using the last one")
    primary = reliability.universe(classes, ("primary",))

    # --- every time step: X(t) from the regression equations, weights from X(t) alone, TOPSIS ---------------------
    steps = {}
    for y in STEPS:
        X_t = analysis.matrix(T_steps, crit, U, y)
        w_t = weighting.step_weights(X_t, crit)
        for f in w_t.feature[w_t.constant]:
            warnings.warn(f"t = {y - STEPS[0]} ({y}): criterion {f} is constant across the ranked cities; d_j = 0, weight 0")
        steps[y] = dict(X=X_t, weights=w_t, result=topsis(X_t, weighting.effective(w_t), directions))
    X = {y: steps[y]["X"] for y in YEARS}
    wt = {y: steps[y]["weights"] for y in YEARS}
    W = {y: weighting.effective(wt[y]) for y in YEARS}
    results = {y: steps[y]["result"] for y in YEARS}
    scores = {y: r["scores"] for y, r in results.items()}

    # --- sensitivity -----------------------------------------------------------------------------------
    sens = []
    cc = {y: analysis.ranked(analysis.matrix(T, crit, primary, y), crit, directions)["scores"] for y in YEARS}
    sens += analysis.compare(scores, cc, "complete case (primary cities only)")
    for prefer in ("state_median", "regression"):
        Ta, _ = imputation.impute(T0, names, pct, prefer=prefer)
        Ua = [g for g in U if not ((Ta.geo_id == g) & (Ta.provenance == "unresolved")).any()]
        sens += analysis.compare(scores, {y: analysis.ranked(analysis.matrix(Ta, crit, Ua, y), crit, directions)["scores"] for y in YEARS},
                                 f"imputation: {prefer.replace('_', ' ')} preferred where accepted")
    for k, lab in [(-1, "imputed values 1 CV-RMSE unfavourable"), (1, "imputed values 1 CV-RMSE favourable")]:
        Ts = analysis.shift_imputed(T, k, pct)
        sens += analysis.compare(scores, {y: analysis.ranked(analysis.matrix(Ts, crit, U, y), crit, directions)["scores"] for y in YEARS}, lab)
    sens += analysis.compare(scores, {y: topsis(X[y], W[2026], directions)["scores"] for y in YEARS},
                             "static 2026 weights in every year (diagnostic only)")
    mc_summary, mc_city = analysis.imputation_monte_carlo(T, crit, U, YEARS, pct, n=n_mc)
    decomp, decomp_city = analysis.decomposition(X, W, directions, YEARS[0])

    weights = pd.concat([weight_table(wt[y], y, info) for y in YEARS], ignore_index=True)
    out = dict(master_cities=len(names), names=names, criteria=crit, values=T, info=info, imputation_audit=imp_audit,
               weights=weights, W=W, quality=q, thresholds=thresholds, threshold=chosen, classes=classes, universe=U,
               primary=primary, X=X, results=results, ranks=analysis.rank_table(results, names),
               sensitivity=pd.DataFrame(sens), mc_summary=mc_summary, mc_city=mc_city, decomposition=decomp,
               decomposition_city=decomp_city, validation=analysis.forecast_validation(T, crit, pct),
               files=inventory.file_inventory(), metrics=inventory.metric_inventory(crit), pct=pct,
               steps=steps, step_weights=pd.concat([weight_table(steps[y]["weights"], y, info) for y in STEPS], ignore_index=True),
               universe_iterations=iteration, projection_audit=projection_audit(T0_steps, pct, U))
    out["coverage"] = coverage_audit(T)
    if verbose:
        print_steps(out)
    if write:
        save(out)
    return out


def weight_table(w: pd.DataFrame, year: int, info: dict) -> pd.DataFrame:
    """weights_by_year.csv layout. The columns of the previous (fitted-function) weights are kept and now hold:
    weight_function = how the weight was obtained; fit_years / years_beyond_fit = the regression training window and
    how far year t lies beyond it; raw_fitted_value = the divergence d_j = 1 - e_j of X(t); clipped_to_zero = constant
    column (d_j = 0, weight 0); recomputed_entropy_* = the same weights (they are the recomputed entropy weights)."""
    win = w.subcategory.map(info["panels"])
    w = w.assign(year=year, weight_function="entropy of regression-projected X(t)",
                 fit_years=[f"{a}-{b}" for a, b in win], years_beyond_fit=[max(0, year - b) for _, b in win],
                 raw_fitted_value=w.divergence, clipped_to_zero=w.constant)
    w["recomputed_entropy_within_weight"] = w.within_weight
    w["recomputed_entropy_effective_weight"] = w.effective_weight
    return w


def projection_audit(T0_steps: pd.DataFrame, pct: set, universe: list[str]) -> pd.DataFrame:
    """Per time step: how the regression extrapolations behave (values from a regression equation, before imputation)."""
    d = T0_steps[T0_steps.provenance.isin(["existing_forecast", "model_generated"])]
    rows = []
    for y, g in d.groupby("year"):
        isp = g.feature.isin(pct)
        pos = g.last_value > 0
        ratio = g.value[pos] / g.last_value[pos]
        u = g.geo_id.isin(universe)
        rows.append(dict(t=y - STEPS[0], year=y, regression_values=len(g), raw_below_zero=int((g.raw_value < 0).sum()),
                         raw_pct_above_100=int(((g.raw_value > 100) & isp).sum()),
                         clipped=int((g.raw_value != g.value).sum()), clipped_ranked_cities=int(((g.raw_value != g.value) & u).sum()),
                         over_3x_or_under_third_of_last_obs=int(((ratio > 3) | (ratio < 1 / 3)).sum())))
    return pd.DataFrame(rows)


def print_steps(out: dict):
    sw = out["step_weights"]
    print(f"Ranked universe: {len(out['universe'])} cities (weights <-> universe converged in {out['universe_iterations']} iteration(s))")
    print("\nWithin-subcategory entropy weights w_{j|k}(t), recomputed from X(t) at every step (effective = 1/8 x within):")
    tab = sw.pivot(index=["subcategory", "feature"], columns="year", values="within_weight")
    tab = tab.reindex(pd.MultiIndex.from_frame(out["criteria"][["subcategory", "feature"]]))
    tab.columns = [f"t={y - STEPS[0]}" for y in tab.columns]
    with pd.option_context("display.width", 250, "display.max_columns", 30, "display.max_rows", 100):
        print(tab.round(3).to_string())
    chk = sw.groupby("year").agg(sum_effective=("effective_weight", "sum"), min_weight=("effective_weight", "min"),
                                 constant_columns=("constant", "sum"))
    chk["max_|sum-1|_within"] = sw.groupby(["year", "subcategory"]).within_weight.sum().sub(1).abs().groupby("year").max()
    print("\nPer-step checks:")
    print(chk.to_string(float_format=lambda v: f"{v:.3g}"))
    print("\nRegression extrapolation audit (values from a regression equation; clipping is the forecast scripts' rule):")
    print(out["projection_audit"].to_string(index=False))
    print()


def coverage_audit(T: pd.DataFrame) -> pd.DataFrame:
    c = T.groupby(["year", "subcategory", "feature", "provenance"]).size().unstack(fill_value=0)
    for col in ("existing_forecast", "model_generated", "imputed", "unresolved"):
        if col not in c.columns:
            c[col] = 0
    c = c[["existing_forecast", "model_generated", "imputed", "unresolved"]]
    c.insert(0, "expected_cities", c.sum(axis=1))
    return c.reset_index()


def save(out: dict):
    RESULTS.mkdir(exist_ok=True); QUALITY.mkdir(exist_ok=True)
    names, cls, q = out["names"], out["classes"].set_index("geo_id"), out["quality"]
    mc = out["mc_city"].set_index(["year", "geo_id"])
    for y, r in out["results"].items():
        s = r["scores"].join(names[["city", "state"]])
        qy = q[q.year == y].set_index("geo_id")
        s = s.join(qy[["n_criteria", "n_imputed", "pct_imputed", "imputed_weight_share"]]).join(cls[["reliability_class"]])
        s = s.join(mc.xs(y)[["rank_p05", "rank_p95", "p_first"]].rename(columns=lambda c: "mc_imputation_" + c))
        s = s.rename_axis("geo_id").reset_index()[["geo_id", "rank", "city", "state", "closeness", "d_pos", "d_neg", "n_criteria",
                                                     "n_imputed", "pct_imputed", "imputed_weight_share", "reliability_class",
                                                     "mc_imputation_rank_p05", "mc_imputation_rank_p95", "mc_imputation_p_first"]]
        s.to_csv(RESULTS / f"rankings_{y}.csv", index=False)
    un = cls[~cls.reliability_class.isin(reliability.RANKED)].join(names[["city", "state"]])
    un.rename_axis("geo_id").reset_index()[["geo_id", "city", "state", "reliability_class", "explanation", "n_imputed",
                                            "n_unresolved", "unresolved_criteria"]].to_csv(RESULTS / "unranked_cities.csv", index=False)
    T = out["values"].copy()
    T["in_ranking"] = T.geo_id.isin(out["universe"])
    rv = []
    for y, r in out["results"].items():
        rv.append(pd.DataFrame({"r": r["R"].stack(), "v": r["V"].stack()}).rename_axis(["geo_id", "feature"]).reset_index().assign(year=y))
    T = T.merge(pd.concat(rv), on=["year", "geo_id", "feature"], how="left")
    cols = ["year", "geo_id", "feature", "subcategory", "direction", "unit", "value", "raw_value", "provenance", "source_file",
            "method", "source_variables", "uncertainty", "n_obs", "first_obs", "last_obs", "last_value", "missing_reason",
            "in_ranking", "r", "v"]
    T[cols].to_csv(RESULTS / "decision_matrices.csv", index=False, float_format="%.12g")
    out["weights"][["year", "subcategory", "feature", "direction", "method", "weight_function", "fit_years", "years_beyond_fit",
                    "raw_fitted_value", "clipped_to_zero", "within_weight", "category_weight", "effective_weight",
                    "recomputed_entropy_within_weight", "recomputed_entropy_effective_weight"]].to_csv(RESULTS / "weights_by_year.csv", index=False)
    pd.concat([r["ideals"].assign(year=y) for y, r in out["results"].items()]).rename_axis("feature").reset_index()[
        ["year", "feature", "direction", "weight", "norm", "A_pos", "A_neg"]].to_csv(RESULTS / "ideal_solutions.csv", index=False)
    rc = out["ranks"].rename_axis("geo_id").reset_index()
    dc = out["decomposition_city"].pivot(index="geo_id", columns="target_year", values=["forecasts", "weights", "interaction"])
    dc.columns = [f"{a}_effect_2026_{b}" for a, b in dc.columns]
    rc.merge(dc.reset_index(), on="geo_id", how="left").to_csv(RESULTS / "rank_changes.csv", index=False)
    full = q.merge(out["classes"][["geo_id", "reliability_class", "explanation"]], on="geo_id").merge(
        names[["city", "state", "population"]].reset_index(), on="geo_id")
    full.to_csv(QUALITY / "city_coverage_audit.csv", index=False)
    out["files"].to_csv(QUALITY / "forecast_file_inventory.csv", index=False)
    out["metrics"].to_csv(QUALITY / "forecast_metric_inventory.csv", index=False)
    out["coverage"].to_csv(QUALITY / "forecast_coverage_audit.csv", index=False)
    out["imputation_audit"].to_csv(QUALITY / "imputation_methods.csv", index=False)
    out["validation"].to_csv(QUALITY / "forecast_validation.csv", index=False)
    out["thresholds"].to_csv(QUALITY / "threshold_comparison.csv", index=False)
    sens = pd.concat([out["sensitivity"], out["mc_summary"].assign(scenario="Monte Carlo redraw of imputed values")], ignore_index=True)
    sens.to_csv(QUALITY / "sensitivity_summary.csv", index=False)
    old = RESULTS / "excluded_cities.csv"
    if old.exists():
        old.unlink()     # superseded by unranked_cities.csv and data_quality/city_coverage_audit.csv
    write_report(out, RESULTS / "DYNAMIC_TOPSIS_RESULTS.md")
    for y, r in out["results"].items():
        top = r["scores"].iloc[0]
        print(f"{y}: winner {names.city[r['scores'].index[0]]} ({r['scores'].index[0]}), C = {top.closeness:.4f}, "
              f"{len(r['scores'])} cities x {r['V'].shape[1]} criteria")


if __name__ == "__main__":
    run()

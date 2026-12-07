"""Metric-specific, cross-validated imputation for values that neither a forecast file nor the existing
trend model can provide (tier 3 of assemble.py).

For each (evaluation year, criterion) with missing cities, candidate methods are evaluated by 5-fold
cross-validation on the cities that do have a tier-1/2 value for that criterion and year:

* geo_donor     same-CBSA (EPA air quality) or same-county (CHR health) value, for metrics whose source is
                published at that geography (assemble.SOURCE_GEO). Exact source value, if a donor exists.
* state_median  median of the same-state cities (>= MIN_STATE_DONORS donors), for spatially structured metrics.
* regression    ridge regression (standardized predictors, alpha = RIDGE_ALPHA) on the criteria that are
                available for EVERY city in that year (no predictor is itself imputed).

Never used: zero-filling, the global mean, historical values in place of forecasts, or other imputed values.
Acceptance rule: a method is used for a criterion only if its cross-validated R^2 (1 - MSE / variance of the
criterion across cities) is >= MIN_CV_R2, i.e. it clearly beats predicting the cross-city mean. The best
accepted method that applies to the city is used; otherwise the value stays missing ("unresolved").
Uncertainty of each imputed value = the method's cross-validated RMSE for that criterion and year.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .assemble import SOURCE_GEO

MIN_STATE_DONORS = 3
RIDGE_ALPHA = 1.0
MIN_CV_R2 = 0.25
N_FOLDS = 5
SEED = 20261116


def _ridge_fit_predict(Xtr, ytr, Xte, alpha=RIDGE_ALPHA):
    mu, sd = Xtr.mean(0), Xtr.std(0)
    sd = np.where(sd > 0, sd, 1.0)
    Ztr, Zte = (Xtr - mu) / sd, (Xte - mu) / sd
    ym = ytr.mean()
    A = Ztr.T @ Ztr + alpha * np.eye(Ztr.shape[1])
    b = np.linalg.solve(A, Ztr.T @ (ytr - ym))
    return ym + Zte @ b


def _state_median(y: pd.Series, state: pd.Series, targets) -> pd.Series:
    out = {}
    for g in targets:
        donors = y[(state.reindex(y.index) == state[g]) & (y.index != g)]
        out[g] = donors.median() if len(donors) >= MIN_STATE_DONORS else np.nan
    return pd.Series(out, dtype=float)


def _geo_donor(y: pd.Series, geo: pd.Series, targets) -> pd.Series:
    out = {}
    for g in targets:
        donors = y[(geo.reindex(y.index) == geo[g]) & (y.index != g)]
        out[g] = donors.median() if len(donors) else np.nan
    return pd.Series(out, dtype=float)


def _predict(method, y, Xp, names, feature, targets):
    if method == "geo_donor":
        return _geo_donor(y, names[SOURCE_GEO[feature]], targets)
    if method == "state_median":
        return _state_median(y, names.state, targets)
    pred = _ridge_fit_predict(Xp.loc[y.index].to_numpy(), y.to_numpy(), Xp.loc[list(targets)].to_numpy())
    return pd.Series(pred, index=list(targets))


def methods_for(feature):
    return (["geo_donor"] if feature in SOURCE_GEO else []) + ["state_median", "regression"]


def cross_validate(y: pd.Series, Xp: pd.DataFrame, names: pd.DataFrame, feature: str) -> pd.DataFrame:
    """5-fold CV of each candidate method on the cities with a value. Returns RMSE, R^2, coverage."""
    rng = np.random.default_rng(SEED)
    folds = rng.permutation(len(y)) % N_FOLDS
    preds = {m: pd.Series(np.nan, index=y.index) for m in methods_for(feature)}
    for k in range(N_FOLDS):
        tr, te = y.index[folds != k], y.index[folds == k]
        for m in preds:
            preds[m].loc[te] = _predict(m, y.loc[tr], Xp, names, feature, te).reindex(te).to_numpy()
    rows = []
    var = float(y.var(ddof=0))
    for m, p in preds.items():
        ok = p.notna()
        mse = float(((p[ok] - y[ok]) ** 2).mean()) if ok.any() else np.nan
        var_ok = float(y[ok].var(ddof=0)) if ok.sum() > 1 else np.nan
        rows.append(dict(method=m, cv_rmse=np.sqrt(mse) if ok.any() else np.nan,
                         cv_r2=1 - mse / var_ok if ok.sum() > 1 and var_ok > 0 else np.nan,
                         cv_coverage=float(ok.mean()), n_train=len(y), cross_city_sd=np.sqrt(var)))
    return pd.DataFrame(rows)


def impute(T: pd.DataFrame, names: pd.DataFrame, pct_features: set, prefer: str | None = None,
           accepted: pd.DataFrame | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fill tier-3 values in the value table T (in a copy). Returns (T, method audit).

    `prefer` (sensitivity analysis only) moves one accepted method to the front of the order.
    The method choice is made ONCE per criterion, from the cross-validation results averaged over the four
    evaluation years (mean CV R^2 >= MIN_CV_R2 to accept; accepted methods ordered by mean CV RMSE), so a
    city-criterion is treated the same way in every year and the ranked universe is consistent over time.
    `accepted` (the audit returned by a previous call) reuses that call's method choice, so the intermediate time
    steps (STEP_YEARS) are imputed with the methods chosen on the four evaluation years.
    """
    T = T.copy()
    wides = {y: Ty.pivot(index="geo_id", columns="feature", values="value") for y, Ty in T.groupby("year")}
    cv_rows = []
    for year, wide in wides.items():
        complete = [f for f in wide.columns if wide[f].notna().all()]
        for feature in wide.columns[wide.isna().any()]:
            cv = cross_validate(wide[feature].dropna(), wide[complete], names, feature)
            cv_rows.append(cv.assign(year=year, feature=feature, n_missing=int(wide[feature].isna().sum())))
    audit = pd.concat(cv_rows, ignore_index=True)
    summ = audit.groupby(["feature", "method"]).agg(mean_cv_r2=("cv_r2", "mean"), min_cv_r2=("cv_r2", "min"),
                                                  mean_cv_rmse_sd=("cv_rmse", "mean")).reset_index()
    summ["accepted"] = summ.mean_cv_r2 >= MIN_CV_R2
    if accepted is not None:      # method choice fixed by an earlier call (intermediate time steps)
        summ = accepted.drop_duplicates(["feature", "method"])[["feature", "method", "mean_cv_r2", "min_cv_r2", "mean_cv_rmse_sd", "accepted"]]
    audit = audit.merge(summ, on=["feature", "method"], how="left")
    audit["n_used"] = 0
    T = T.set_index(["year", "geo_id", "feature"]).sort_index()
    for year, wide in wides.items():
        complete = [f for f in wide.columns if wide[f].notna().all()]
        Xp = wide[complete]
        for feature in wide.columns[wide.isna().any()]:
            y = wide[feature].dropna()
            targets = wide.index[wide[feature].isna()]
            s_f = summ[(summ.feature == feature) & summ.accepted].sort_values("mean_cv_rmse_sd")
            if prefer is not None:      # sensitivity: try this (accepted) method first
                s_f = pd.concat([s_f[s_f.method == prefer], s_f[s_f.method != prefer]])
            filled = pd.Series(np.nan, index=targets); used = pd.Series("", index=targets, dtype=object)
            for m in s_f.method:
                todo = filled.index[filled.isna()]
                if len(todo) == 0:
                    break
                p = _predict(m, y, Xp, names, feature, todo).reindex(todo)
                filled.loc[todo] = p
                used.loc[p.index[p.notna()]] = m
            filled = filled.clip(lower=0.0)
            if feature in pct_features:
                filled = filled.clip(upper=100.0)
            a = audit[(audit.year == year) & (audit.feature == feature)].set_index("method")
            for m in a.index:
                audit.loc[(audit.year == year) & (audit.feature == feature) & (audit.method == m), "n_used"] = int((used == m).sum())
            for g in targets:
                key = (year, g, feature)
                if pd.notna(filled[g]):
                    m = used[g]
                    T.loc[key, ["value", "provenance", "method", "uncertainty"]] = [filled[g], "imputed", m, a.cv_rmse[m]]
                    T.loc[key, "source_variables"] = (
                        f"{feature} of same-{SOURCE_GEO.get(feature, '').replace('_code', '').replace('_fips', '')} cities" if m == "geo_donor" else
                        f"{feature} of >= {MIN_STATE_DONORS} same-state cities" if m == "state_median" else
                        f"ridge on the {len(complete)} criteria available for every city (imputation_methods.csv)")
                else:
                    T.loc[key, "provenance"] = "unresolved"
                    T.loc[key, "missing_reason"] = T.loc[key, "missing_reason"] + "; no validated imputation method applies"
    T = T.reset_index()
    T.loc[T.provenance == "missing", "provenance"] = "unresolved"
    return T, audit

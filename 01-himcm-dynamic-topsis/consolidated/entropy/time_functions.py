"""Weight-versus-time functions for the yearly entropy weights.

Two procedures exist in the source folders; each subcategory keeps the one its team used.

AICc procedure (abhi-entropy notebook cells 56-68; Economic, Healthcare, Education, Safety)
    t = year - first window year. Families: constant, linear, quadratic, exponential, saturating,
    logistic, power (per feature) and softmax_linear / softmax_quadratic (joint, in centred-log-ratio
    space). AICc with K = parameters + 1; among converged families that stay >= 0 on the window,
    take those within 2 AICc of the best, choose the fewest parameters, tie-break by LOO-CV RMSE.
    Fitted values are clipped at 0 and divided by their sum each year.
    (The notebook's LOWESS curve was a plotted benchmark only and is not reproduced.)

LOOCV procedure (urban 21_fit_topsis_weight_curves.py + curve_fit_utils.py; Environment, Youth,
    Transportation, City investment)
    x = year - 2010, balanced_2010_2024 weights. Models: constant, linear, logarithmic, exponential,
    power, quadratic. Choose the simplest model within 0.01 of the best leave-one-out R^2.
    Fitted values are clipped at 0 and divided by their sum (equal weights if the sum is 0).

weights_at(functions, year) evaluates either kind. Neither source defined behaviour outside the
fitted years, so years outside the window raise unless allow_extrapolation=True.
"""
from __future__ import annotations

import json
import math
import warnings

import numpy as np
import pandas as pd
from scipy import optimize, stats
from scipy.optimize import least_squares

FUNCTION_COLUMNS = ["subcategory", "feature", "procedure", "model", "parameters", "t_origin_year", "fit_start",
                    "fit_end", "n_years", "r2", "rmse", "aicc", "loo_cv_rmse", "loocv_r2"]


# =============================================================================================
# AICc procedure (abhi-entropy)
# =============================================================================================
def f_const(t, a): return np.full_like(np.asarray(t, float), a)
def f_lin(t, a, b): return a + b * t
def f_quad(t, a, b, c): return a + b * t + c * t ** 2
def f_exp(t, a, b): return a * np.exp(b * t)
def f_sat(t, a, b, c): return a + b * (1 - np.exp(-c * t))
def f_logis(t, K, r, m): return K / (1 + np.exp(-r * (t - m)))
def f_pow(t, a, b): return a * (t + 1) ** b


FAMILIES = {"constant": (f_const, 1), "linear": (f_lin, 2), "quadratic": (f_quad, 3), "exponential": (f_exp, 2),
            "saturating": (f_sat, 3), "logistic": (f_logis, 3), "power": (f_pow, 2)}
PARAM_NAMES = {"constant": ["a"], "linear": ["a", "b"], "quadratic": ["a", "b", "c"], "exponential": ["a", "b"],
               "saturating": ["a", "b", "c"], "logistic": ["K", "r", "m"], "power": ["a", "b"]}
GRID_STEPS = 200


def fit_family(name, t, w):
    """Least-squares fit of one family to one series; None if it fails (notebook fit_family)."""
    f, k = FAMILIES[name]
    try:
        if name in ("constant", "linear", "quadratic"):
            return np.polyfit(t, w, k - 1)[::-1] if name != "constant" else np.array([w.mean()])
        if name in ("exponential", "power"):
            return optimize.curve_fit(f, t, w, p0=[w[0], 0.0], maxfev=20000)[0]
        if name == "saturating":
            return optimize.curve_fit(f, t, w, p0=[w[0], w[-1] - w[0], 0.3],
                                      bounds=([-1, -1, 1e-4], [2, 2, 10]), maxfev=20000)[0]
        if name == "logistic":
            best = None
            for r0 in (-0.5, -0.1, 0.1, 0.5):
                try:
                    p = optimize.curve_fit(f, t, w, p0=[max(w) * 1.2, r0, t.mean()],
                                           bounds=([1e-6, -5, -30], [1.5, 5, 45]), maxfev=20000)[0]
                    sse = ((f(t, *p) - w) ** 2).sum()
                    if best is None or sse < best[1]:
                        best = (p, sse)
                except Exception:
                    pass
            return None if best is None else best[0]
    except Exception:
        return None


def family_predict(name, params, t):
    return FAMILIES[name][0](np.asarray(t, float), *params)


def _clr_coefs(W: pd.DataFrame, t, degree):
    Lw = np.log(W.clip(lower=1e-12))
    clr = Lw.sub(Lw.mean(axis=1), axis=0)
    return pd.DataFrame({j: np.polyfit(t, clr[j].to_numpy(), degree)[::-1] for j in W.columns}).T


def softmax_predict(coefs: pd.DataFrame, t) -> pd.DataFrame:
    t = np.atleast_1d(np.asarray(t, float))
    Z = np.column_stack([sum(coefs.loc[j].iloc[d] * t ** d for d in range(coefs.shape[1])) for j in coefs.index])
    Z = Z - Z.max(axis=1, keepdims=True)
    E = np.exp(Z)
    return pd.DataFrame(E / E.sum(axis=1, keepdims=True), columns=coefs.index)


def _metrics(w, what, k):
    n = len(w); resid = w - what; sse = float((resid ** 2).sum()); sst = float(((w - w.mean()) ** 2).sum())
    K = k + 1
    r2 = 1 - sse / sst if sst > 0 else np.nan
    aicc = n * np.log(max(sse, 1e-300) / n) + 2 * K + (2 * K * (K + 1) / (n - K - 1) if n - K - 1 > 0 else np.inf)
    dw = float(np.sum(np.diff(resid) ** 2) / np.sum(resid ** 2)) if np.sum(resid ** 2) > 0 else np.nan
    shap = float(stats.shapiro(resid).pvalue) if n >= 3 and np.ptp(resid) > 0 else np.nan
    return dict(n=n, k_params=k, r2=r2, rmse=math.sqrt(sse / n), aicc=aicc, durbin_watson=dw, shapiro_p=shap)


def fit_aicc(weights: pd.DataFrame):
    """Fit every family to every feature of ONE subcategory; select per the AICc rule.

    weights: standard weight table (one subcategory, one sample_mode).
    Returns (functions, comparison, fitted): selected functions, all candidate fits, and the
    renormalized fitted weights for each window year."""
    sub = weights.subcategory.iloc[0]
    W = weights.pivot(index="year", columns="feature", values="weight")
    years = W.index.to_numpy()
    t = (years - years[0]).astype(float)
    tgrid = np.linspace(0, t[-1], GRID_STEPS)
    rows, params = [], {}
    soft = {}
    for deg, name in [(1, "softmax_linear"), (2, "softmax_quadratic")]:
        coefs = _clr_coefs(W, t, deg)
        loo = np.zeros_like(W.to_numpy())
        for i in range(len(t)):
            mask = np.arange(len(t)) != i
            loo[i] = softmax_predict(_clr_coefs(W.iloc[mask], t[mask], deg), [t[i]]).to_numpy()[0]
        soft[name] = (coefs, softmax_predict(coefs, t), pd.DataFrame(loo, columns=W.columns))
    for j in W.columns:
        w = W[j].to_numpy()
        for name, (f, k) in FAMILIES.items():
            p = fit_family(name, t, w)
            if p is None or not np.all(np.isfinite(p)):
                rows.append(dict(feature=j, model=name, converged=False))
                continue
            loo = []
            for i in range(len(t)):
                mask = np.arange(len(t)) != i
                pi = fit_family(name, t[mask], w[mask])
                loo.append(family_predict(name, pi, [t[i]])[0] if pi is not None else np.nan)
            loo = np.array(loo)
            pd_ = dict(zip(PARAM_NAMES[name], map(float, p)))
            params[(j, name)] = pd_
            rows.append(dict(feature=j, model=name, **_metrics(w, family_predict(name, p, t), k),
                             loo_cv_rmse=float(np.sqrt(np.nanmean((loo - w) ** 2))) if np.isfinite(loo).all() else np.nan,
                             nonneg_on_range=bool((family_predict(name, p, tgrid) >= 0).all()), converged=True,
                             parameters=json.dumps(pd_)))
        for name, (coefs, fitted, loo) in soft.items():
            k = coefs.shape[1]
            allc = {jj: list(map(float, coefs.loc[jj])) for jj in coefs.index}
            params[(j, name)] = {"own": {f"c{d}": float(coefs.loc[j].iloc[d]) for d in range(k)}, "all": allc}
            rows.append(dict(feature=j, model=name, **_metrics(w, fitted[j].to_numpy(), k),
                             loo_cv_rmse=float(np.sqrt(np.mean((loo[j].to_numpy() - w) ** 2))),
                             nonneg_on_range=True, converged=True, parameters=json.dumps(params[(j, name)])))
    comp = pd.DataFrame(rows)
    chosen = {}
    for j, d in comp.groupby("feature", sort=False):
        ok = d[d.converged.astype(bool) & d.nonneg_on_range.fillna(False).astype(bool) & np.isfinite(d.aicc.astype(float))].copy()
        ok["dA"] = ok.aicc - ok.aicc.min()
        chosen[j] = ok[ok.dA <= 2].sort_values(["k_params", "loo_cv_rmse"]).iloc[0].model
    comp["chosen"] = [chosen[r.feature] == r.model for r in comp.itertuples()]
    comp.insert(0, "subcategory", sub)
    sel = comp[comp.chosen].set_index("feature").loc[list(W.columns)].reset_index()
    functions = pd.DataFrame(dict(subcategory=sub, feature=sel.feature, procedure="aicc", model=sel.model,
                                  parameters=sel.parameters, t_origin_year=int(years[0]), fit_start=int(years[0]),
                                  fit_end=int(years[-1]), n_years=len(years), r2=sel.r2, rmse=sel.rmse, aicc=sel.aicc,
                                  loo_cv_rmse=sel.loo_cv_rmse, loocv_r2=np.nan))[FUNCTION_COLUMNS]
    return functions, comp, fitted_weights(functions, years, observed=W)


# =============================================================================================
# LOOCV procedure (urban curve_fit_utils.py / 21_fit_topsis_weight_curves.py)
# =============================================================================================
MODELS = {"constant": 1, "linear": 2, "logarithmic": 2, "exponential": 2, "power": 2, "quadratic": 3}
DELTA_CV_R2 = .01
URBAN_ORIGIN = 2010


def model_predict(name, c, x):
    x = np.asarray(x, dtype=float)
    if name == "constant": return np.full_like(x, c[0], dtype=float)
    if name == "linear": return c[0] + c[1] * x
    if name == "quadratic": return c[0] + c[1] * x + c[2] * x * x
    if name == "logarithmic": return c[0] + c[1] * np.log(x + 1)
    if name == "exponential": return c[0] * np.exp(np.clip(c[1] * x, -50, 50))
    if name == "power": return c[0] * np.power(x + 1, c[1])
    raise ValueError(name)


def model_fit(name, x, y):
    x = np.asarray(x, dtype=float); y = np.asarray(y, dtype=float)
    if name == "constant": c = np.array([y.mean()])
    elif name == "linear": c = np.linalg.lstsq(np.column_stack([np.ones(len(x)), x]), y, rcond=None)[0]
    elif name == "quadratic": c = np.linalg.lstsq(np.column_stack([np.ones(len(x)), x, x * x]), y, rcond=None)[0]
    elif name == "logarithmic": c = np.linalg.lstsq(np.column_stack([np.ones(len(x)), np.log(x + 1)]), y, rcond=None)[0]
    elif name in ("exponential", "power"):
        xx = x if name == "exponential" else np.log(x + 1)
        init = np.linalg.lstsq(np.column_stack([np.ones(len(x)), xx]), np.log(np.clip(y, 1e-8, None)), rcond=None)[0]
        start = np.array([np.clip(np.exp(np.clip(init[0], -20, 20)), 1e-6, 2), np.clip(init[1], -5, 5)])
        bounds = ([1e-8, -2], [2, 2]) if name == "exponential" else ([1e-8, -10], [2, 10])
        c = least_squares(lambda q: model_predict(name, q, x) - y, start, bounds=bounds, max_nfev=5000).x
    else:
        raise ValueError(name)
    return np.asarray(c, dtype=float)


def model_evaluate(name, x, y):
    x = np.asarray(x, dtype=float); y = np.asarray(y, dtype=float); n = len(y); k = MODELS[name]
    c = model_fit(name, x, y); hat = model_predict(name, c, x); res = y - hat; sse = float(res @ res)
    sst = float((y - y.mean()) @ (y - y.mean()))
    r2 = 1 - sse / sst if sst else 1.
    aic = n * np.log(max(sse / n, 1e-15)) + 2 * k
    aicc = aic + 2 * k * (k + 1) / (n - k - 1) if n > k + 1 else np.nan
    press = 0.
    for i in range(n):
        keep = np.arange(n) != i
        cc = model_fit(name, x[keep], y[keep]); press += (y[i] - float(model_predict(name, cc, [x[i]])[0])) ** 2
    cv = 1 - press / sst if sst else np.nan
    return c, dict(model=name, parameters_k=k, r2=r2, aicc=aicc, loocv_r2=cv, loo_cv_rmse=float(np.sqrt(press / n)),
                   rmse=math.sqrt(sse / n), coefficients=json.dumps([float(v) for v in c]))


def fit_loocv(weights: pd.DataFrame):
    """Fit the six models to every feature of ONE urban category (balanced weights) and select."""
    sub = weights.subcategory.iloc[0]
    W = weights.pivot(index="year", columns="feature", values="weight")
    years = W.index.to_numpy()
    x = (years - URBAN_ORIGIN).astype(float)
    rows, chosen = [], {}
    for j in W.columns:
        y = W[j].to_numpy(dtype=float)
        if not np.isfinite(y).all():
            raise ValueError(f"{j}: weights must be finite")
        cand = []
        for name in MODELS:
            c, m = model_evaluate(name, x, y)
            cand.append(m)
            rows.append(dict(subcategory=sub, feature=j, **m))
        bestcv = max(cand, key=lambda r: r["loocv_r2"])
        near = [r for r in cand if r["loocv_r2"] >= bestcv["loocv_r2"] - DELTA_CV_R2]
        chosen[j] = sorted(near, key=lambda r: (r["parameters_k"], -r["loocv_r2"]))[0]
    comp = pd.DataFrame(rows)
    comp["chosen"] = [chosen[r.feature]["model"] == r.model for r in comp.itertuples()]
    functions = pd.DataFrame([dict(subcategory=sub, feature=j, procedure="loocv", model=m["model"],
                                   parameters=m["coefficients"], t_origin_year=URBAN_ORIGIN, fit_start=int(years[0]),
                                   fit_end=int(years[-1]), n_years=len(years), r2=m["r2"], rmse=m["rmse"], aicc=m["aicc"],
                                   loo_cv_rmse=m["loo_cv_rmse"], loocv_r2=m["loocv_r2"]) for j, m in chosen.items()])
    return functions[FUNCTION_COLUMNS], comp, fitted_weights(functions, years, observed=W)


# =============================================================================================
# Evaluation (both procedures)
# =============================================================================================
def _raw_value(row, t: float) -> float:
    p = json.loads(row.parameters)
    if row.procedure == "loocv":
        return float(model_predict(row.model, p, [t])[0])
    if row.model.startswith("softmax"):
        allc = pd.DataFrame(p["all"]).T
        return float(softmax_predict(allc, [t])[row.feature].iloc[0])
    return float(family_predict(row.model, list(p.values()), [t])[0])


def weights_at(functions: pd.DataFrame, year: int, allow_extrapolation: bool = False) -> pd.Series:
    """Weight vector (sums to 1) for ONE subcategory in `year`, from its fitted functions."""
    if functions.subcategory.nunique() != 1:
        raise ValueError("pass the functions of exactly one subcategory")
    lo, hi = int(functions.fit_start.iloc[0]), int(functions.fit_end.iloc[0])
    if not lo <= year <= hi:
        msg = f"{functions.subcategory.iloc[0]}: year {year} is outside the fitted years {lo}-{hi}."
        if not allow_extrapolation:
            raise ValueError(msg + " Pass allow_extrapolation=True to evaluate anyway.")
        warnings.warn(msg + " Extrapolating.")
    t = year - int(functions.t_origin_year.iloc[0])
    raw = pd.Series({r.feature: _raw_value(r, t) for r in functions.itertuples()}).clip(lower=0)
    total = raw.sum()
    if total > 0:
        return raw / total
    if functions.procedure.iloc[0] == "loocv":          # urban rule: equal weights if all fitted values <= 0
        return pd.Series(1 / len(raw), index=raw.index)
    raise ValueError("all fitted weights are <= 0")


def fitted_weights(functions: pd.DataFrame, years, observed: pd.DataFrame | None = None) -> pd.DataFrame:
    """Renormalized fitted weights for each year (long table)."""
    rows = []
    for y in years:
        w = weights_at(functions, int(y))
        for j, v in w.items():
            rows.append(dict(subcategory=functions.subcategory.iloc[0], feature=j, year=int(y), fitted_weight=float(v),
                             observed_weight=float(observed.loc[y, j]) if observed is not None else np.nan))
    return pd.DataFrame(rows)

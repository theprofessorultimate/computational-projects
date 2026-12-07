"""Vectorised per-city trend forecasts on the model's own training panels (9.4b, 9.4c, 9.5).

For every criterion a (cities x years) array of observations in the subcategory's training window is built from
assemble.training_panels (exactly the data the repo's regressions are fitted on). Methods take a boolean `train`
mask over the years and return raw (unclipped) predictions for the target years:

  ols        OLS time trend on all training years: the repo's regression (forecasts.linear_trend_forecasts uses
             x = year - first year, an origin shift that leaves OLS predictions unchanged). Equality with the model's
             X(t) is asserted in s9_4.
  recent     OLS on the last RECENT_WINDOW training years only (falls back to `ols` if < 4 observations there)
  theil_sen  median of pairwise slopes; intercept = median(y) - slope x median(year)
  loglinear  OLS on log(y), back-transformed (falls back to `ols` if any training value <= 0)
  damped     OLS level at the last observed year, slope damped by phi per year: L + b phi (1 - phi^h) / (1 - phi)
  naive      last observed value (no change)
"""
from __future__ import annotations

import warnings

import numpy as np

from . import config as C

METHODS = ["ols", "recent", "theil_sen", "loglinear", "damped", "naive"]
METHOD_LABEL = {"ols": "Baseline: OLS trend, full window", "recent": f"OLS trend, last {C.RECENT_WINDOW} years",
                "theil_sen": "Theil-Sen robust trend", "loglinear": "Log-linear trend",
                "damped": f"Damped trend (φ = {C.DAMPING_PHI})", "naive": "No change (last value)"}


def history_arrays(base: dict) -> dict:
    """feature -> dict(geo, t (years), Y (n, T) with NaN, pct, sub)."""
    out = {}
    for sub, p in base["panels"].items():
        years = np.arange(p["start"], p["end"] + 1)
        for f in p["features"]:
            w = p["panel"].pivot_table(index="geo_id", columns="year", values=f, aggfunc="first").reindex(columns=years)
            out[f] = dict(geo=w.index.to_numpy(), t=years.astype(float), Y=w.to_numpy(float), pct=f in base["pct"], sub=sub)
    return out


def ols_fit(Y, t, M):
    """Masked OLS per row: mean y, slope, mean t, Sxx, n, residual variance s^2 (n - 2 d.o.f.)."""
    n = M.sum(1).astype(float)
    Y0 = np.where(M, Y, 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        tm = (M * t).sum(1) / n
        ym = Y0.sum(1) / n
        dt = np.where(M, t[None] - tm[:, None], 0.0)
        sxx = (dt ** 2).sum(1)
        b = (dt * (Y0 - ym[:, None]) * M).sum(1) / sxx
        res = np.where(M, Y0 - ym[:, None] - b[:, None] * dt, 0.0)
        s2 = (res ** 2).sum(1) / (n - 2)
    return ym, b, tm, sxx, n, s2


def last_obs(Y, t, M):
    idx = np.where(M, np.arange(len(t))[None], -1).max(1)
    ok = idx >= 0
    return (np.where(ok, t[np.clip(idx, 0, None)], np.nan),
            np.where(ok, Y[np.arange(len(Y)), np.clip(idx, 0, None)], np.nan))


def predict(Y, t, train, targets, method: str) -> np.ndarray:
    M = ~np.isnan(Y) & train[None]
    targets = np.asarray(targets, float)
    ym, b, tm, *_ = ols_fit(Y, t, M)
    base = ym[:, None] + b[:, None] * (targets[None] - tm[:, None])
    if method == "ols":
        return base
    if method == "recent":
        Mr = M & (t[None] >= t[train].max() - C.RECENT_WINDOW + 1)
        y2, b2, t2, *_ = ols_fit(Y, t, Mr)
        return np.where((Mr.sum(1) >= 4)[:, None], y2[:, None] + b2[:, None] * (targets[None] - t2[:, None]), base)
    if method == "theil_sen":
        i, j = np.triu_indices(len(t), 1)
        ok = M[:, i] & M[:, j]
        sl = np.where(ok, (Y[:, j] - Y[:, i]) / (t[j] - t[i]), np.nan)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            bs = np.nanmedian(sl, 1)
            a = np.nanmedian(np.where(M, Y, np.nan), 1) - bs * np.nanmedian(np.where(M, t[None], np.nan), 1)
        return a[:, None] + bs[:, None] * targets[None]
    if method == "loglinear":
        pos = (np.where(M, Y, 1.0) > 0).all(1)
        L = np.where(M & pos[:, None], np.log(np.where(Y > 0, Y, 1.0)), np.nan)
        yl, bl, tl, *_ = ols_fit(L, t, M & pos[:, None])
        with np.errstate(over="ignore", invalid="ignore"):
            pl = np.exp(yl[:, None] + bl[:, None] * (targets[None] - tl[:, None]))
        return np.where(pos[:, None], pl, base)
    lt, ly = last_obs(Y, t, M)
    if method == "damped":
        phi = C.DAMPING_PHI
        L = ym + b * (lt - tm)
        h = np.maximum(targets[None] - lt[:, None], 0)
        return L[:, None] + b[:, None] * phi * (1 - phi ** h) / (1 - phi)
    if method == "naive":
        return np.repeat(ly[:, None], len(targets), 1)
    raise ValueError(method)


def clip_domain(v, pct: bool):
    """The forecast scripts' rule (kept by the model): >= 0, and <= 100 for percentages."""
    v = np.maximum(v, 0.0)
    return np.minimum(v, 100.0) if pct else v

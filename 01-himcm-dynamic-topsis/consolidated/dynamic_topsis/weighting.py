"""Time-dependent criterion weights: entropy recomputed from scratch at every time step.

For every time step t (calendar year 2026 + t, t = 0..15) the decision matrix X(t) holds each city's value of every
criterion from that criterion's regression equation (the per-city OLS trend of forecasts.linear_trend_forecasts,
domain-clipped as both forecast scripts do; tiers in assemble.py, imputed cells in imputation.py). The weights of
year t are computed from X(t) alone, with the standard entropy weight method, implemented here (`step_weights`,
`entropy_weights_np`); no other entropy code is called:

    z_ij = min-max preference-scaled value: (x - lo)/(hi - lo) for a benefit, costs reversed; constant column -> z = 0
    p_ij = z_ij / sum_i z_ij
    e_j  = -(1/ln n) * sum_i p_ij ln p_ij        (0 ln 0 = 0; sum_i z_ij = 0 -> e_j = 1)
    d_j  = 1 - e_j,      w_{j|k} = d_j / sum_{l in k} d_l      (within subcategory k)

Each subcategory keeps its own team's edge-case conventions (CONVENTIONS, the same ones as before): cost reversal
written 1 - (x - lo)/(hi - lo) [window] or (hi - x)/(hi - lo) [shared_cohort]; shared_cohort clips e_j to [0, 1];
if every d_j of a subcategory is 0, shared_cohort gives equal weights 1/m and window raises. A constant column has
d_j = 0, so weight 0, and is reported (`constant`) and warned about by the caller.

Category weights W_k = 1/8 for each of the eight project subcategories (team decision, consistent with the urban
project's equal-category rule). Effective weight w_j(t) = W_k * w_{j|k}(t); sums to 1.

Legacy functions (`entropy_weights`, `extrapolated_curve_weights`, `curve_weights`: the previous primary weights
from the fitted weight-vs-time functions) are kept unchanged below because sensitivity-analysis/ and the tests
import them; run.py no longer calls them.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from common import OUTPUTS
from entropy import SUBCATEGORIES, core, methods

N_CATEGORIES = 8
CATEGORY_WEIGHT = 1 / N_CATEGORIES

# Conventions of the two original implementations (see entropy/core.py docstring).
CONVENTIONS = {
    "window": dict(cost_form="one_minus", clip_entropy=False, all_zero_divergence="error"),
    "shared_cohort": dict(cost_form="reflect", clip_entropy=True, all_zero_divergence="equal"),
}


def module_method(subcategory: str) -> str:
    return "shared_cohort" if subcategory in methods.URBAN_CATEGORIES else "window"


# ---------------------------------------------------------------------------------------------
# Per-step entropy weights (primary)
# ---------------------------------------------------------------------------------------------
def _layout(crit: pd.DataFrame) -> dict:
    """Column-wise conventions for the criteria in crit order."""
    meth = crit.subcategory.map(module_method)
    return dict(benefit=(crit.direction == "BENEFIT").to_numpy(),
                one_minus=(meth.map(lambda m: CONVENTIONS[m]["cost_form"]) == "one_minus").to_numpy(),
                clip=meth.map(lambda m: CONVENTIONS[m]["clip_entropy"]).to_numpy(bool),
                group=pd.factorize(crit.subcategory)[0], method=meth.to_numpy(),
                equal_if_zero=meth.map(lambda m: CONVENTIONS[m]["all_zero_divergence"] == "equal").to_numpy(bool))


def entropy_weights_np(X: np.ndarray, crit: pd.DataFrame) -> dict:
    """Entropy weights for a stack of decision matrices X (..., cities, criteria), criteria in crit order.

    Returns arrays (..., criteria): constant, entropy, divergence, within_weight, effective_weight.
    """
    if crit.subcategory.nunique() != N_CATEGORIES:
        raise ValueError(f"expected {N_CATEGORIES} subcategories, got {crit.subcategory.nunique()}")
    X = np.asarray(X, dtype=float)
    if not np.isfinite(X).all():
        raise ValueError("entropy weights need a complete, finite decision matrix (NaN/inf found)")
    L = _layout(crit)
    n = X.shape[-2]
    if n < 2:
        raise ValueError(f"need at least 2 cities, got {n}")
    lo, hi = X.min(-2, keepdims=True), X.max(-2, keepdims=True)
    const = (hi == lo)[..., 0, :]
    span = np.where(hi > lo, hi - lo, 1.0)
    up = (X - lo) / span
    z = np.where(L["benefit"], up, np.where(L["one_minus"], 1 - up, (hi - X) / span))
    z = np.where(hi > lo, z, 0.0)
    total = z.sum(-2, keepdims=True)
    p = z / np.where(total > 0, total, 1.0)
    plogp = np.where(p > 0, p * np.log(np.where(p > 0, p, 1.0)), 0.0)          # 0 ln 0 = 0
    e = -plogp.sum(-2) / np.log(n)
    e = np.where(total[..., 0, :] > 0, e, 1.0)
    e = np.where(const, 1.0, e)
    e = np.where(L["clip"], np.clip(e, 0.0, 1.0), e)
    d = 1 - e
    w = np.empty_like(d)
    for k in range(N_CATEGORIES):
        cols = L["group"] == k
        dk = d[..., cols]
        s = dk.sum(-1, keepdims=True)
        if (s == 0).any():
            if not L["equal_if_zero"][cols][0]:
                raise ValueError(f"every criterion of {crit.subcategory[cols].iloc[0]} has zero divergence; weights undefined")
        w[..., cols] = np.where(s > 0, dk / np.where(s > 0, s, 1.0), 1.0 / cols.sum())
    return dict(constant=const, entropy=e, divergence=d, within_weight=w, effective_weight=CATEGORY_WEIGHT * w)


def step_weights(X: pd.DataFrame, crit: pd.DataFrame) -> pd.DataFrame:
    """Within-subcategory and effective entropy weights computed from one time step's decision matrix X(t)."""
    if list(X.columns) != list(crit.feature):
        raise ValueError("columns of X must be the criteria in crit order")
    r = entropy_weights_np(X.to_numpy(), crit)
    w = crit[["feature", "subcategory", "direction"]].reset_index(drop=True).copy()
    w["method"] = _layout(crit)["method"]
    for k in ("constant", "entropy", "divergence", "within_weight"):
        w[k] = r[k]
    w["category_weight"] = CATEGORY_WEIGHT
    w["effective_weight"] = r["effective_weight"]
    return w


def effective(w: pd.DataFrame) -> pd.Series:
    """The effective-weight vector (index = feature) of a step_weights table."""
    return w.set_index("feature").effective_weight


# ---------------------------------------------------------------------------------------------
# Legacy (previous primary method; not used by run.py)
# ---------------------------------------------------------------------------------------------


def entropy_weights(X: pd.DataFrame, crit: pd.DataFrame) -> pd.DataFrame:
    """Within-subcategory entropy weights and effective weights for the matrix X (one year)."""
    if crit.subcategory.nunique() != N_CATEGORIES:
        raise ValueError(f"expected {N_CATEGORIES} subcategories, got {crit.subcategory.nunique()}")
    parts = []
    for sub, c in crit.groupby("subcategory", sort=False):
        conv = CONVENTIONS[module_method(sub)]
        w = core.entropy_weights_one_year(X[list(c.feature)], dict(zip(c.feature, c.direction)), **conv)
        parts.append(w.assign(subcategory=sub, method=module_method(sub)))
    w = pd.concat(parts, ignore_index=True)
    w["category_weight"] = CATEGORY_WEIGHT
    w["effective_weight"] = w.category_weight * w.weight
    w = w.rename(columns={"weight": "within_weight"})
    return w.set_index("feature").loc[list(crit.feature)].reset_index()


def extrapolated_curve_weights(crit: pd.DataFrame, year: int) -> pd.Series:
    """Sensitivity only: each module's fitted weights_at(year, allow_extrapolation=True) x 1/8."""
    functions = pd.read_csv(OUTPUTS / "weight_functions.csv")
    out = {}
    for name, mod in SUBCATEGORIES.items():
        fn = functions[functions.subcategory == mod.SUBCATEGORY]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            w = mod.weights_at(fn, year, allow_extrapolation=True)
        out.update((CATEGORY_WEIGHT * w).to_dict())
    return pd.Series(out).reindex(crit.feature)


def curve_weights(crit: pd.DataFrame, year: int) -> pd.DataFrame:
    """PRIMARY weights for evaluation year `year`: each subcategory's fitted time-dependent entropy weight
    function (entropy.<module>.weights_at, outputs/weight_functions.csv) evaluated at `year`, times the
    category weight 1/8.

    The fitted functions end in 2024, so every evaluation year (2026-2041) is an extrapolation.
    `allow_extrapolation=True` is passed explicitly, never by default: the evaluation years are fixed by the
    task, the guard exists to stop *silent* extrapolation, and every extrapolated weight is reported here
    (years beyond the fit, raw fitted value, whether it was clipped at 0 by weights_at's own rule).
    """
    from entropy.time_functions import _raw_value

    functions = pd.read_csv(OUTPUTS / "weight_functions.csv")
    rows = []
    for name, mod in SUBCATEGORIES.items():
        fn = functions[functions.subcategory == mod.SUBCATEGORY]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")      # the extrapolation warning is recorded in the columns below
            w = mod.weights_at(fn, year, allow_extrapolation=True)
        for r in fn.itertuples():
            raw = _raw_value(r, year - int(r.t_origin_year))
            rows.append(dict(feature=r.feature, subcategory=mod.SUBCATEGORY, method=module_method(mod.SUBCATEGORY),
                             weight_function=r.model, fit_years=f"{r.fit_start}-{r.fit_end}",
                             years_beyond_fit=max(0, year - int(r.fit_end)), raw_fitted_value=raw,
                             clipped_to_zero=bool(raw <= 0), within_weight=float(w[r.feature])))
    w = pd.DataFrame(rows).set_index("feature").loc[list(crit.feature)].reset_index()
    w.insert(2, "direction", crit.direction.to_numpy())
    w["category_weight"] = CATEGORY_WEIGHT
    w["effective_weight"] = w.category_weight * w.within_weight
    return w

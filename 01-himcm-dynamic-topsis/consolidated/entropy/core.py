"""Mathematical primitives shared by every subcategory.

Two families of entropy are used in the source folders:

1. Entropy WEIGHTS (value-share entropy). For one year and one subcategory, with n cities:
       z_ij = min-max preference-scaled value (costs reversed; constant feature -> all zeros)
       p_ij = z_ij / sum_i z_ij
       e_j  = -(1/ln n) * sum_i p_ij ln p_ij        (0 ln 0 = 0; sum_i z_ij = 0 -> e_j = 1)
       d_j  = 1 - e_j,      w_j = d_j / sum_k d_k
   abhi-entropy notebook (cells 48/50) and urban 16_dynamic_topsis_weights.py both implement this.
   Their only differences are edge-case conventions, kept as parameters:
     * cost reversal written 1-(x-lo)/(hi-lo) [abhi] vs (hi-x)/(hi-lo) [urban]: algebraically equal,
       floating-point results can differ in the last bit;
     * urban clips e_j to [0, 1]; abhi does not (e_j is in [0, 1] mathematically);
     * if every d_j = 0 the urban code returns equal weights 1/m; the abhi code would divide 0/0
       (NaN, then fail its sum-to-1 assertion) -> here it raises.

2. BINNED (distributional) entropy, descriptive only, used by urban 12_entropy.py,
   12_entropy_2024.py, 14_investment_entropy.py and 15_historical_youth_sports.py:
       values are assigned to quantile bins; p_k = share of cities in bin k;
       H = -sum_k p_k ln p_k / ln(K)  (K = number of bins).
"""
from __future__ import annotations

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------------------------
# Entropy weights
# ---------------------------------------------------------------------------------------------
def minmax_preference_scale(x, direction: str, cost_form: str = "reflect"):
    """Min-max scale one feature across cities, oriented so higher = better.

    Returns (z, lo, hi, is_constant). A constant feature returns all zeros.
    cost_form: "reflect" -> (hi - x)/(hi - lo)  [urban 16];  "one_minus" -> 1 - (x - lo)/(hi - lo)  [abhi].
    """
    x = np.asarray(x, dtype=float)
    if np.isnan(x).any():
        raise ValueError("entropy weights need a complete city cohort (NaN found)")
    lo, hi = float(x.min()), float(x.max())
    if hi == lo:
        return np.zeros(len(x)), lo, hi, True
    if direction == "COST":
        z = (hi - x) / (hi - lo) if cost_form == "reflect" else 1 - (x - lo) / (hi - lo)
    elif direction == "BENEFIT":
        z = (x - lo) / (hi - lo)
    else:
        raise ValueError(f"direction must be BENEFIT or COST, got {direction!r}")
    return z, lo, hi, False


def normalized_entropy(z, n: int | None = None, clip: bool = False) -> float:
    """e = -(1/ln n) sum p ln p with p = z / sum z; zero shares contribute 0; sum z = 0 -> 1."""
    z = np.asarray(z, dtype=float)
    n = len(z) if n is None else n
    total = float(z.sum())
    if total <= 0:
        return 1.0
    p = z / total
    p = p[p > 0]
    e = float(-np.sum(p * np.log(p)) / np.log(n))
    return min(1.0, max(0.0, e)) if clip else e


def entropy_weights_one_year(X: pd.DataFrame, directions: dict, *, cost_form: str = "reflect",
                             clip_entropy: bool = False, all_zero_divergence: str = "error") -> pd.DataFrame:
    """Entropy weights for ONE subcategory and ONE year.

    X: cities x features (complete, raw values). directions: feature -> "BENEFIT"/"COST".
    all_zero_divergence: "equal" (urban: w = 1/m) or "error" (abhi).
    Returns one row per feature: direction, min_value, max_value, constant, entropy, divergence, weight.
    """
    n = len(X)
    if n < 2:
        raise ValueError(f"need at least 2 cities, got {n}")
    rows = {}
    for j in X.columns:
        z, lo, hi, const = minmax_preference_scale(X[j].to_numpy(), directions[j], cost_form)
        e = 1.0 if const else normalized_entropy(z, n, clip=clip_entropy)
        rows[j] = dict(direction=directions[j], min_value=lo, max_value=hi, constant=const, entropy=e, divergence=1 - e)
    out = pd.DataFrame.from_dict(rows, orient="index")
    dsum = out.divergence.sum()
    if dsum == 0:
        if all_zero_divergence != "equal":
            raise ValueError("every feature has zero divergence; weights undefined")
        out["weight"] = 1 / len(out)
    else:
        out["weight"] = out.divergence / dsum
    return out.rename_axis("feature").reset_index()


def scaled_matrix(X: pd.DataFrame, directions: dict, cost_form: str = "reflect") -> pd.DataFrame:
    """The min-max preference-scaled matrix used inside the weights (useful input for TOPSIS)."""
    return pd.DataFrame({j: minmax_preference_scale(X[j].to_numpy(), directions[j], cost_form)[0] for j in X.columns},
                        index=X.index)


# ---------------------------------------------------------------------------------------------
# Binned (distributional) entropy
# ---------------------------------------------------------------------------------------------
def quantile_edges(pooled, n_bins: int = 5):
    """Pooled quantile cut points (np.unique of quantiles), outer edges nudged outward so the
    extremes fall inside. Returns None when fewer than two nonzero-width bins exist."""
    pooled = np.asarray(pooled, dtype=float)
    if not len(pooled):
        return None
    cuts = np.unique(np.quantile(pooled, np.linspace(0, 1, n_bins + 1)))
    if len(cuts) < 3:
        return None
    edges = cuts.copy()
    edges[0] = np.nextafter(edges[0], -np.inf)
    edges[-1] = np.nextafter(edges[-1], np.inf)
    return edges


def binned_entropy(values, edges) -> float:
    """Normalized Shannon entropy of the city distribution over fixed bins (12_entropy.shannon)."""
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if not len(arr):
        return np.nan
    bins = len(edges) - 1
    if bins < 2:
        return np.nan
    code = np.digitize(arr, edges[1:-1], right=True)
    counts = np.bincount(code, minlength=bins).astype(float)
    p = counts[counts > 0] / len(arr)
    return float(-(p * np.log(p)).sum() / np.log(bins))


def binned_entropy_zero_bin(values, edges, has_zero: bool):
    """14_investment_entropy.entropy: zero values get their own bin when has_zero.
    Returns (normalized entropy, number of occupied bins)."""
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if not len(values):
        return np.nan, 0
    if has_zero:
        codes = np.zeros(len(values), dtype=int)
        positive = values > 0
        codes[positive] = 1 + np.digitize(values[positive], edges[1:-1], right=True)
        bins = (len(edges) - 1) + 1
    else:
        codes = np.digitize(values, edges[1:-1], right=True)
        bins = len(edges) - 1
    counts = np.bincount(codes, minlength=bins).astype(float)
    p = counts[counts > 0] / len(values)
    return float(-(p * np.log(p)).sum()) / np.log(bins), int((counts > 0).sum())

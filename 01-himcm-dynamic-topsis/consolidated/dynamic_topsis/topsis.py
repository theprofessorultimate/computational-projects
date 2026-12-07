"""TOPSIS for one decision matrix and one weight vector.

    r_ij = x_ij / sqrt(sum_i x_ij^2)                 (vector normalization; all-zero column -> r = 0)
    v_ij = w_j r_ij
    A+_j = max_i v_ij (benefit) | min_i v_ij (cost);  A-_j = min_i v_ij (benefit) | max_i v_ij (cost)
    D+_i = ||v_i - A+||,  D-_i = ||v_i - A-||
    C_i  = D-_i / (D+_i + D-_i)   (C_i = 0.5 if both distances are 0)
Ranks: descending C; ties share the best rank (method="min").
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def topsis(X: pd.DataFrame, weights: pd.Series, directions: pd.Series) -> dict:
    if not X.columns.equals(weights.index) or not X.columns.equals(directions.index):
        raise ValueError("criteria of X, weights and directions must be identical and in the same order")
    if X.isna().any().any() or not np.isfinite(X.to_numpy()).all():
        raise ValueError("decision matrix contains NaN/inf")
    if (weights < 0).any() or not np.isclose(weights.sum(), 1):
        raise ValueError("weights must be non-negative and sum to 1")
    if (X < 0).any().any():
        raise ValueError("vector normalization needs non-negative values")
    norm = np.sqrt((X ** 2).sum())
    R = X.div(norm.replace(0, np.nan), axis=1).fillna(0.0)
    V = R * weights
    benefit = directions == "BENEFIT"
    a_pos = V.max().where(benefit, V.min())
    a_neg = V.min().where(benefit, V.max())
    d_pos = np.sqrt(((V - a_pos) ** 2).sum(axis=1))
    d_neg = np.sqrt(((V - a_neg) ** 2).sum(axis=1))
    denom = d_pos + d_neg
    c = (d_neg / denom.replace(0, np.nan)).fillna(0.5)
    scores = pd.DataFrame({"closeness": c, "d_pos": d_pos, "d_neg": d_neg})
    scores["rank"] = scores.closeness.rank(ascending=False, method="min").astype(int)
    scores = scores.rename_axis("geo_id").reset_index().sort_values(["rank", "geo_id"], kind="stable").set_index("geo_id")
    ideals = pd.DataFrame({"direction": directions, "weight": weights, "norm": norm, "A_pos": a_pos, "A_neg": a_neg})
    return dict(R=R, V=V, ideals=ideals, scores=scores)

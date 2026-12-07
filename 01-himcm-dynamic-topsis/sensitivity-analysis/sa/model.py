"""The submitted dynamic TOPSIS model, imported (never re-implemented), plus a fast exact engine for simulations.

build_baseline() calls consolidated/dynamic_topsis/run.run(write=False): the same function that writes the
committed results. It returns, for every time step t = 0..15, the regression-projected decision matrix X(t), the
entropy weights recomputed from X(t) (weighting.step_weights) and the TOPSIS result. Nothing is re-derived here.

Fast engine (exact, not an approximation). For a fixed X(t), vector normalisation R(t) does not depend on the weights,
and with non-negative weights the ideal points are A+_j = w_j * max_i r_ij (benefit; min for cost) and
A-_j = w_j * min_i r_ij. Hence
    D+_i^2 = sum_j w_j^2 (r_ij - r+_j)^2 = (P w^2)_i,   D-_i^2 = (M w^2)_i,   C_i = D-_i / (D+_i + D-_i),
so thousands of weight vectors are scored with two matrix products. Equality with the repo's topsis() is asserted
in s9_0_baseline.py (baseline weights at all 16 steps and random weight vectors).
"""
from __future__ import annotations

import pickle
import re

import numpy as np
import pandas as pd

from . import config as C

_LSAD = re.compile(r"\s+(city|town|village|borough|urban county|metropolitan government|metro government|"
                   r"unified government|consolidated government|municipality|CDP)( \(balance\))?$")


def build_baseline(force: bool = False) -> dict:
    """Run the submitted model once (about 2 minutes) and cache what the analyses need."""
    f = C.CACHE / "baseline.pkl"
    if f.exists() and not force:
        return pickle.loads(f.read_bytes())
    from common import load_master
    from dynamic_topsis import assemble, run as R
    out = R.run(write=False, n_mc=20, verbose=False)          # n_mc only affects the repo's own imputation MC
    master = load_master()
    crit = out["criteria"]
    base = dict(
        crit=crit, names=out["names"], universe=list(out["universe"]), pct=set(out["pct"]),
        directions=crit.set_index("feature").direction, history=out["info"]["history"],
        windows=out["info"]["panels"], panels=assemble.training_panels(master, crit),
        steps={y: dict(X=s["X"], weights=s["weights"], scores=s["result"]["scores"]) for y, s in out["steps"].items()},
        sensitivity=out["sensitivity"], universe_iterations=out["universe_iterations"])
    f.write_bytes(pickle.dumps(base))
    return base


def short_name(names: pd.DataFrame, g: str) -> str:
    return f"{_LSAD.sub('', names.city[g].rsplit(',', 1)[0])}, {names.state[g]}"


def ranks_from(Cl: np.ndarray, axis: int = -1) -> np.ndarray:
    """Rank 1 = highest closeness (ordinal; exact ties do not occur in these data)."""
    order = np.argsort(-Cl, axis=axis, kind="stable")
    r = np.empty_like(order)
    np.put_along_axis(r, order, np.arange(1, Cl.shape[axis] + 1).reshape([-1 if a == (axis % Cl.ndim) else 1
                                                                          for a in range(Cl.ndim)]), axis=axis)
    return r


class Engine:
    """Exact vectorised TOPSIS on the model's own X(t) for many weight vectors."""

    def __init__(self, base: dict, X: dict | None = None):
        crit = base["crit"]
        self.features = list(crit.feature)
        self.kidx = np.array([C.CATEGORIES.index(s) for s in crit.subcategory])
        benefit = (crit.direction == "BENEFIT").to_numpy()
        X = X or {y: s["X"] for y, s in base["steps"].items()}
        self.cities = list(next(iter(X.values())).index)
        self.years = sorted(X)
        self.P, self.M, self.within = {}, {}, {}
        for y in self.years:
            x = X[y].loc[self.cities, self.features].to_numpy(float)
            n = np.sqrt((x ** 2).sum(0))
            R = np.divide(x, n, out=np.zeros_like(x), where=n > 0)
            rp = np.where(benefit, R.max(0), R.min(0)); rn = np.where(benefit, R.min(0), R.max(0))
            self.P[y], self.M[y] = (R - rp) ** 2, (R - rn) ** 2
            if y in base["steps"]:
                self.within[y] = base["steps"][y]["weights"].set_index("feature").within_weight.loc[self.features].to_numpy()

    def crit_weights(self, cat: np.ndarray, y: int, within: np.ndarray | None = None) -> np.ndarray:
        """Category weights (..., 8) -> criterion weights (..., 39) = W_k x w_{j|k}(t); renormalised to sum 1."""
        cat = np.asarray(cat, float)
        cat = cat / cat.sum(-1, keepdims=True)
        w = cat[..., self.kidx] * (self.within[y] if within is None else within)
        return w / w.sum(-1, keepdims=True)

    def closeness_w(self, w: np.ndarray, y: int) -> np.ndarray:
        """Criterion weights (D, 39) -> closeness (D, cities)."""
        w2 = np.atleast_2d(w) ** 2
        dp, dn = np.sqrt(w2 @ self.P[y].T), np.sqrt(w2 @ self.M[y].T)
        s = dp + dn
        return np.where(s > 0, dn / np.where(s > 0, s, 1), 0.5)

    def closeness(self, rule, cat: np.ndarray, within: dict | None = None) -> np.ndarray:
        """Closeness (D, cities) under a decision rule for category weights cat (D, 8) or (8,)."""
        cat = np.atleast_2d(cat)
        if rule == C.COMBINED:
            return np.mean([self.closeness(y, cat, within) for y in C.HORIZONS.values()], axis=0)
        wi = None if within is None else within[rule]
        return self.closeness_w(self.crit_weights(cat, rule, wi), rule)


def baseline_table(base: dict, eng: Engine) -> pd.DataFrame:
    """Closeness and rank of every ranked city under each step year and the combined rule (baseline weights)."""
    t = pd.DataFrame(index=eng.cities)
    for y in eng.years:
        t[f"C_{y}"] = base["steps"][y]["scores"].closeness.reindex(eng.cities)
    t[f"C_{C.COMBINED}"] = t[[f"C_{y}" for y in C.HORIZONS.values()]].mean(1)
    for r in eng.years + [C.COMBINED]:
        t[f"rank_{r}"] = ranks_from(t[f"C_{r}"].to_numpy()[None])[0]
    t.insert(0, "city", [short_name(base["names"], g) for g in t.index])
    return t.rename_axis("geo_id")


def leader(bt: pd.DataFrame, rule) -> str:
    return bt[f"rank_{rule}"].idxmin()


def wilson(k, n, z=1.959963984540054):
    k, n = np.asarray(k, float), np.asarray(n, float)
    p = k / n
    den = 1 + z ** 2 / n
    c = (p + z ** 2 / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / den
    return c - h, c + h


def city_colors(focus: list[str]) -> dict:
    return {g: C.OKABE_ITO[i] if i < len(C.OKABE_ITO) else C.OTHER_GREY for i, g in enumerate(focus)}

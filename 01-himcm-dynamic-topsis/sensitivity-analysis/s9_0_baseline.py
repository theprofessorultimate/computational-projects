#!/usr/bin/env python3
"""Step 0: reproduce the submitted dynamic TOPSIS exactly before any perturbation.

Asserted checks (results/baseline_check.csv):
  1. the ranked universe, closeness and rank in 2026/2031/2036/2041 equal consolidated/results/rankings_<year>.csv;
  2. the effective weights equal consolidated/results/weights_by_year.csv;
  3. at every step t = 0..15 the weights are the entropy weights of that step's X(t) (weighting.step_weights called
     again on X(t)), sum to 1, and equal 1/8 x within-category weight;
  4. the fast engine (sa/model.Engine) equals the repo's topsis() at every step with the model's weights, and for
     random weight vectors.
Also fixes the focus cities and their colours used in every figure.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from sa import config as C
from sa import model as M


def focus_cities(bt: pd.DataFrame, eng: M.Engine) -> list[str]:
    """Top 5 under the combined rule, each horizon's #1 and each persona's combined #1; ordered by combined rank."""
    s = set(bt.nsmallest(5, f"rank_{C.COMBINED}").index)
    s |= {M.leader(bt, y) for y in C.HORIZONS.values()}
    for p in C.PERSONAS.values():
        s.add(eng.cities[int(eng.closeness(C.COMBINED, p["w"])[0].argmax())])
    return sorted(s, key=lambda g: bt.loc[g, f"rank_{C.COMBINED}"])


def main(force: bool = False) -> dict:
    from dynamic_topsis import weighting
    from dynamic_topsis.topsis import topsis
    base = M.build_baseline(force)
    eng = M.Engine(base)
    res = C.CONSOLIDATED / "results"
    checks = []

    def check(name, ok, detail=""):
        checks.append(dict(check=name, passed=bool(ok), detail=detail))
        assert ok, f"BASELINE CHECK FAILED: {name} {detail}"

    U = sorted(base["universe"])
    check("ranked universe = 545 cities", len(U) == 545 and eng.cities == U, f"{len(U)} cities")
    for y in [2026, 2031, 2036, 2041]:
        f = pd.read_csv(res / f"rankings_{y}.csv", dtype={"geo_id": str}).set_index("geo_id")
        s = base["steps"][y]["scores"]
        check(f"{y}: same cities as rankings_{y}.csv", set(f.index) == set(s.index))
        d = float((f.closeness - s.closeness.reindex(f.index)).abs().max())
        check(f"{y}: closeness equals rankings_{y}.csv", d < 1e-12, f"max |diff| {d:.1e}")
        check(f"{y}: rank equals rankings_{y}.csv", (f["rank"] == s["rank"].reindex(f.index)).all())
        check(f"{y}: #1 city equals the repo's", f.index[0] == s.index[0], M.short_name(base["names"], s.index[0]))
    W = pd.read_csv(res / "weights_by_year.csv")
    for y in [2026, 2031, 2036, 2041]:
        a = W[W.year == y].set_index("feature").effective_weight
        b = base["steps"][y]["weights"].set_index("feature").effective_weight
        check(f"{y}: weights equal weights_by_year.csv", float((a - b.loc[a.index]).abs().max()) < 1e-15)
    worst_sum, worst_rec, worst_eng = 0.0, 0.0, 0.0
    for y in C.STEP_YEARS:
        st = base["steps"][y]
        w = st["weights"]
        worst_sum = max(worst_sum, abs(w.effective_weight.sum() - 1))
        again = weighting.step_weights(st["X"], base["crit"])
        worst_rec = max(worst_rec, float((again.effective_weight - w.effective_weight).abs().max()))
        assert np.allclose(w.effective_weight, w.within_weight / 8, atol=1e-16)
        c = eng.closeness(y, C.BASE_CAT)[0]
        worst_eng = max(worst_eng, float(np.abs(c - st["scores"].closeness.reindex(eng.cities).to_numpy()).max()))
    check("t = 0..15: effective weights sum to 1", worst_sum < 1e-12, f"max |sum - 1| {worst_sum:.1e}")
    check("t = 0..15: weights = entropy of X(t) (step_weights re-run)", worst_rec == 0.0, f"max |diff| {worst_rec:.1e}")
    check("t = 0..15: engine closeness = repo topsis()", worst_eng < 1e-12, f"max |diff| {worst_eng:.1e}")
    g = C.rng(999)
    worst = 0.0
    for y in (2031, 2041):
        for _ in range(5):
            cat = g.dirichlet(np.full(8, 2.0))
            w = eng.crit_weights(cat, y)
            ref = topsis(base["steps"][y]["X"], pd.Series(w, index=eng.features), base["directions"].loc[eng.features])["scores"]
            worst = max(worst, float(np.abs(eng.closeness_w(w, y)[0] - ref.closeness.reindex(eng.cities).to_numpy()).max()))
    check("engine = repo topsis() for 10 random weight vectors", worst < 1e-12, f"max |diff| {worst:.1e}")

    bt = M.baseline_table(base, eng)
    focus = focus_cities(bt, eng)
    colors = M.city_colors(focus)
    pd.DataFrame(checks).to_csv(C.RES / "baseline_check.csv", index=False)
    cols = ["city"] + [f"{p}_{r}" for r in C.RULES for p in ("rank", "C")]
    bt[cols].sort_values(f"rank_{C.COMBINED}").to_csv(C.RES / "baseline_rankings.csv", float_format="%.6f")
    pd.DataFrame({"geo_id": focus, "city": [bt.city[g] for g in focus], "color": [colors[g] for g in focus],
                  **{f"rank_{r}": [bt.loc[g, f"rank_{r}"] for g in focus] for r in C.RULES}}).to_csv(C.RES / "focus_cities.csv", index=False)
    print(f"Step 0: {len(checks)} baseline checks passed")
    for r in C.RULES:
        top = bt.sort_values(f"rank_{r}").head(3)
        print(f"  {C.rule_label(r):34s} " + "; ".join(f"{c} {v:.4f}" for c, v in zip(top.city, top[f'C_{r}'])))
    return dict(base=base, eng=eng, bt=bt, focus=focus, colors=colors)


if __name__ == "__main__":
    main()

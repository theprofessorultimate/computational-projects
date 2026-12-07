#!/usr/bin/env python3
"""9.4 Sensitivity to metric assumptions and forecasting.

(a) Leave-one-category-out: category k gets weight 0, the other seven 1/7 each (within-category entropy weights as
    computed by the model).
(b) Alternative regression forms for the metric projections (sa/series.py): every regression-based cell of X(t) is
    re-projected with the alternative; cells the model fills by imputation (no regression equation) keep the model's
    values. The entropy weights are RECOMPUTED from each scenario's X(t) with the repo's weighting.step_weights and
    ranked with the repo's topsis(). The OLS scenario must reproduce the baseline (asserted).
(c) Forecast uncertainty: OLS prediction-interval draws for every regression cell,
        y*(t) = yhat(t) + s [e_a / sqrt(n) + e_b (t - tbar) / sqrt(Sxx)] + s e_t,   e ~ N(0, 1),
    with the parameter errors (e_a, e_b) shared across t (a coherent trajectory) and e_t independent per year, so each
    year's marginal variance is the usual prediction variance s^2 (1 + 1/n + (t - tbar)^2 / Sxx). Values are clipped to
    the domain, the entropy weights are recomputed inside every draw (repo weighting.entropy_weights_np) and TOPSIS is
    run with the repo's analysis.closeness_np. 2,000 draws at 1x and 2x the residual s.d.
(d) Normalisation: TOPSIS with vector (model), min-max, z-score and sum normalisation; the weights are the model's
    entropy weights (they come from X(t), not from the TOPSIS normalisation). The vector variant must equal the repo.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import kendalltau

from sa import config as C
from sa import model as M
from sa import series as S


# ---------------------------------------------------------------------------------------------------- (a)
def leave_one_out(ctx) -> pd.DataFrame:
    eng, bt = ctx["eng"], ctx["bt"]
    rows = []
    for k, cat in enumerate(C.CATEGORIES):
        w = np.full(8, 1 / 7); w[k] = 0.0
        for r in C.RULES:
            Cl = eng.closeness(r, w)[0]
            R = M.ranks_from(Cl[None])[0]
            rows.append(pd.DataFrame({"dropped": cat, "rule": r, "geo_id": eng.cities, "city": bt.city.reindex(eng.cities).to_numpy(),
                                      "closeness": Cl, "rank": R,
                                      "baseline_rank": bt[f"rank_{r}"].reindex(eng.cities).to_numpy()}))
    d = pd.concat(rows, ignore_index=True)
    d["rank_improvement"] = d.baseline_rank - d["rank"]
    return d


def loo_summary(d: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (cat, r), g in d.groupby(["dropped", "rule"], sort=False):
        w = g.loc[g["rank"].idxmin()]
        b = g.loc[g.baseline_rank.idxmin()]
        rows.append(dict(dropped=cat, rule=r, winner=w.city, baseline_winner=b.city, winner_changes=w.geo_id != b.geo_id,
                         baseline_winner_new_rank=int(b["rank"]), kendall_tau=kendalltau(g["rank"], g.baseline_rank).statistic,
                         mean_abs_rank_change=g.rank_improvement.abs().mean()))
    return pd.DataFrame(rows)


def fig_loo(d: pd.DataFrame, ctx):
    import matplotlib.pyplot as plt
    from matplotlib.colors import SymLogNorm
    from matplotlib.patches import Rectangle
    C.apply_style()
    dc = d[d.rule == C.COMBINED]
    cities = sorted(set(ctx["focus"]) | set(dc[dc["rank"] == 1].geo_id), key=lambda g: ctx["bt"].loc[g, f"rank_{C.COMBINED}"])
    Zi = dc.pivot(index="dropped", columns="geo_id", values="rank_improvement").loc[C.CATEGORIES, cities]
    Zr = dc.pivot(index="dropped", columns="geo_id", values="rank").loc[C.CATEGORIES, cities]
    lim = max(5, np.abs(Zi.to_numpy()).max())
    fig, ax = plt.subplots(figsize=(C.FULL_W, 2.95))
    im = ax.imshow(Zi.to_numpy(), cmap="RdBu", norm=SymLogNorm(linthresh=1, vmin=-lim, vmax=lim, base=10), aspect="auto")
    for i in range(Zi.shape[0]):
        for j in range(Zi.shape[1]):
            v, rk = int(Zi.iat[i, j]), int(Zr.iat[i, j])
            ax.text(j, i, f"{v:+d}".replace("-", "\u2212") if v else "0", ha="center", va="center", fontsize=7.8,
                    color="white" if abs(v) >= 15 else "black", fontweight="bold" if rk == 1 else "normal")
            if rk == 1:
                ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec="black", lw=1.4))
    ax.set_xticks(range(len(cities)))
    ax.set_xticklabels([f"{ctx['bt'].city[g].split(',')[0]}\n(#{int(ctx['bt'].loc[g, f'rank_{C.COMBINED}'])})" for g in cities], fontsize=7.6)
    for t, g in zip(ax.get_xticklabels(), cities):
        t.set_color(ctx["colors"].get(g, "black"))
    ax.set_yticks(range(8)); ax.set_yticklabels([f"drop {C.CAT_SHORT[c]}" for c in C.CATEGORIES])
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.01, ticks=[-50, -10, -1, 0, 1, 10, 50])
    cb.ax.set_yticklabels(["\u221250", "\u221210", "\u22121", "0", "+1", "+10", "+50"])
    cb.set_label("Rank change (+ = moves up; symlog)", fontsize=8)
    cb.outline.set_linewidth(0.4)
    rec = ctx["focus"][0]
    kept = int((dc[dc.geo_id == rec]["rank"] == 1).sum())
    fig.suptitle(f"Dropping one category: {ctx['bt'].city[rec].split(',')[0]} stays #1 in {kept} of 8 cases (combined rule; outlined = #1)",
                 x=0.01, ha="left", fontsize=9.5)
    fig.tight_layout()
    C.save(fig, "fig_9-4_leave-one-out")
    plt.close(fig)


# ---------------------------------------------------------------------------------------------------- shared
def regression_cells(base, H, eng):
    """Per feature: rows of H[f] and city positions in X for universe cities with a regression equation."""
    hist = base["history"]
    elig = hist[hist.eligible_for_model].groupby("feature").geo_id.apply(set)
    pos = {g: i for i, g in enumerate(eng.cities)}
    cells = {}
    for j, f in enumerate(eng.features):
        h = H[f]
        rows = [i for i, g in enumerate(h["geo"]) if g in pos and g in elig.get(f, set())]
        cells[f] = dict(j=j, rows=np.array(rows, int), cities=np.array([pos[h["geo"][i]] for i in rows], int))
    return cells


def scenario_X(base, H, cells, eng, method, years) -> dict:
    X = {}
    for y in years:
        x = base["steps"][y]["X"].loc[eng.cities, eng.features].copy()
        a = x.to_numpy(float).copy()
        for f, c in cells.items():
            h = H[f]
            p = S.predict(h["Y"][c["rows"]], h["t"], np.ones(len(h["t"]), bool), [y], method)[:, 0]
            a[c["cities"], c["j"]] = S.clip_domain(p, h["pct"])
        X[y] = pd.DataFrame(a, index=x.index, columns=x.columns)
    return X


# ---------------------------------------------------------------------------------------------------- (b)
def forecast_scenarios(ctx, H, cells) -> tuple[pd.DataFrame, pd.DataFrame]:
    from dynamic_topsis import weighting
    from dynamic_topsis.topsis import topsis
    base, eng, bt = ctx["base"], ctx["eng"], ctx["bt"]
    rows, ranks = [], []
    rec = M.leader(bt, C.COMBINED)
    for m in S.METHODS:
        X = scenario_X(base, H, cells, eng, m, list(C.HORIZONS.values()))
        Cl = {}
        for y in C.HORIZONS.values():
            w = weighting.step_weights(X[y], base["crit"])
            Cl[y] = topsis(X[y], weighting.effective(w), base["directions"].loc[eng.features])["scores"].closeness.reindex(eng.cities).to_numpy()
            if m == "ols":
                d = np.abs(X[y].to_numpy() - base["steps"][y]["X"].loc[eng.cities, eng.features].to_numpy()).max()
                assert d < 1e-6, f"regenerated OLS differs from the model's X({y}) by {d}"
                dc = np.abs(Cl[y] - bt[f"C_{y}"].reindex(eng.cities).to_numpy()).max()
                assert dc < 1e-9, f"OLS scenario closeness differs from the baseline by {dc}"
        Cl[C.COMBINED] = np.mean([Cl[y] for y in C.HORIZONS.values()], axis=0)
        for r in C.RULES:
            R = M.ranks_from(Cl[r][None])[0]
            b = bt[f"rank_{r}"].reindex(eng.cities).to_numpy()
            o = np.argsort(-Cl[r])
            rows.append(dict(method=m, label=S.METHOD_LABEL[m], rule=r, winner=bt.city[eng.cities[o[0]]], C_winner=Cl[r][o[0]],
                             runner_up=bt.city[eng.cities[o[1]]], baseline_winner_rank=int(R[eng.cities.index(M.leader(bt, r))]),
                             recommended_city_rank=int(R[eng.cities.index(rec)]),
                             kendall_tau_vs_baseline=kendalltau(R, b).statistic,
                             top10_overlap=len(set(o[:10]) & set(np.argsort(b)[:10]))))
            ranks.append(pd.DataFrame({"method": m, "rule": r, "geo_id": eng.cities, "rank": R, "closeness": Cl[r]}))
    return pd.DataFrame(rows), pd.concat(ranks, ignore_index=True)


# ---------------------------------------------------------------------------------------------------- (c)
def forecast_uncertainty(ctx, H, cells) -> tuple[pd.DataFrame, pd.DataFrame]:
    from dynamic_topsis import analysis, weighting
    base, eng, bt = ctx["base"], ctx["eng"], ctx["bt"]
    benefit = (base["crit"].direction == "BENEFIT").to_numpy()
    years = list(C.HORIZONS.values())
    fits = {}
    for f, c in cells.items():
        h = H[f]
        Y = h["Y"][c["rows"]]
        ym, b, tm, sxx, n, s2 = S.ols_fit(Y, h["t"], ~np.isnan(Y))
        fits[f] = (ym, b, tm, sxx, n, np.sqrt(s2))
    X0 = {y: base["steps"][y]["X"].loc[eng.cities, eng.features].to_numpy(float) for y in years}
    win_rows, rank_rows, setup = [], [], []
    rec = M.leader(bt, C.COMBINED)
    for si, scale in enumerate([0.0] + C.FORECAST_SD_SCALES):
        g = C.rng(400 + si)
        D = 25 if scale == 0 else C.FORECAST_DRAWS
        Ws = {r: [] for r in C.RULES}
        Rk = {r: [] for r in C.RULES}
        for start in range(0, D, 250):
            nd = min(250, D - start)
            Xd = {y: np.repeat(X0[y][None], nd, 0) for y in years}
            for f, c in cells.items():
                ym, b, tm, sxx, n, s = fits[f]
                k = len(ym)
                ea, eb = g.standard_normal((nd, k)), g.standard_normal((nd, k))
                for y in years:
                    et = g.standard_normal((nd, k))
                    dt = y - tm
                    v = ym + b * dt + scale * s * (ea / np.sqrt(n) + eb * dt / np.sqrt(sxx) + et)
                    Xd[y][:, c["cities"], c["j"]] = S.clip_domain(v, H[f]["pct"])
            Cl = {}
            for y in years:
                w = weighting.entropy_weights_np(Xd[y], base["crit"])["effective_weight"]
                Cl[y] = analysis.closeness_np(Xd[y], w[:, None, :], benefit)
            Cl[C.COMBINED] = np.mean([Cl[y] for y in years], axis=0)
            for r in C.RULES:
                Ws[r].append(Cl[r].argmax(1)); Rk[r].append(M.ranks_from(Cl[r]))
        if scale == 0:          # zero noise = the model's own regression -> must reproduce the baseline
            for y in years:
                d = np.abs(Cl[y][0] - bt[f"C_{y}"].reindex(eng.cities).to_numpy()).max()
                assert d < 1e-9, f"zero-noise forecast draw differs from baseline by {d}"
            continue
        for r in C.RULES:
            win = np.concatenate(Ws[r]); R = np.concatenate(Rk[r])
            lead = eng.cities.index(M.leader(bt, r))
            cnt = pd.Series(win).value_counts()
            for i, k in cnt.items():
                lo, hi = M.wilson(k, len(win))
                win_rows.append(dict(sd_scale=scale, rule=r, draws=len(win), geo_id=eng.cities[i], city=bt.city[eng.cities[i]],
                                     win_share=k / len(win), ci_low=lo, ci_high=hi, is_baseline_leader=i == lead))
            for gid in ctx["focus"]:
                j = eng.cities.index(gid)
                rank_rows.append(dict(sd_scale=scale, rule=r, geo_id=gid, city=bt.city[gid],
                                      baseline_rank=int(bt.loc[gid, f"rank_{r}"]), P_rank1=float((R[:, j] == 1).mean()),
                                      P_top3=float((R[:, j] <= 3).mean()), P_top10=float((R[:, j] <= 10).mean()),
                                      median_rank=float(np.median(R[:, j])), rank_p05=float(np.percentile(R[:, j], 5)),
                                      rank_p95=float(np.percentile(R[:, j], 95))))
    return pd.DataFrame(win_rows), pd.DataFrame(rank_rows)


# ---------------------------------------------------------------------------------------------------- (d)
def topsis_norm(X: np.ndarray, w: np.ndarray, benefit: np.ndarray, kind: str) -> np.ndarray:
    if kind == "vector":
        n = np.sqrt((X ** 2).sum(0)); R = np.divide(X, n, out=np.zeros_like(X), where=n > 0)
    elif kind == "minmax":
        lo, hi = X.min(0), X.max(0); R = np.divide(X - lo, hi - lo, out=np.zeros_like(X), where=hi > lo)
    elif kind == "zscore":
        sd = X.std(0); R = np.divide(X - X.mean(0), sd, out=np.zeros_like(X), where=sd > 0)
    elif kind == "sum":
        s = X.sum(0); R = np.divide(X, s, out=np.zeros_like(X), where=s > 0)
    V = R * w
    ap = np.where(benefit, V.max(0), V.min(0)); an = np.where(benefit, V.min(0), V.max(0))
    dp = np.sqrt(((V - ap) ** 2).sum(1)); dn = np.sqrt(((V - an) ** 2).sum(1))
    return np.where(dp + dn > 0, dn / np.where(dp + dn > 0, dp + dn, 1), 0.5)


NORMS = {"vector": "Vector (model)", "minmax": "Min-max", "zscore": "z-score", "sum": "Sum"}


def normalisation(ctx) -> pd.DataFrame:
    base, eng, bt = ctx["base"], ctx["eng"], ctx["bt"]
    benefit = (base["crit"].direction == "BENEFIT").to_numpy()
    rows = []
    Cl = {k: {} for k in NORMS}
    for y in C.HORIZONS.values():
        X = base["steps"][y]["X"].loc[eng.cities, eng.features].to_numpy(float)
        w = base["steps"][y]["weights"].set_index("feature").effective_weight.loc[eng.features].to_numpy()
        for k in NORMS:
            Cl[k][y] = topsis_norm(X, w, benefit, k)
        d = np.abs(Cl["vector"][y] - bt[f"C_{y}"].reindex(eng.cities).to_numpy()).max()
        assert d < 1e-12, f"vector-normalised re-implementation differs from the repo by {d}"
    for k in NORMS:
        Cl[k][C.COMBINED] = np.mean([Cl[k][y] for y in C.HORIZONS.values()], axis=0)
        for r in C.RULES:
            R = M.ranks_from(Cl[k][r][None])[0]
            b = bt[f"rank_{r}"].reindex(eng.cities).to_numpy()
            o = np.argsort(-Cl[k][r])
            rows.append(dict(normalisation=NORMS[k], rule=r, winner=bt.city[eng.cities[o[0]]],
                             top1_match=bool(R[np.argmin(b)] == 1), kendall_tau_vs_vector=kendalltau(R, b).statistic,
                             top10_overlap=len(set(o[:10]) & set(np.argsort(b)[:10])),
                             recommended_city_rank=int(R[eng.cities.index(M.leader(bt, C.COMBINED))])))
    return pd.DataFrame(rows)


def main(ctx):
    d = leave_one_out(ctx)
    d.to_csv(C.RES / "9-4a_leave_one_out_all_cities.csv", index=False)
    loo_summary(d).to_csv(C.RES / "9-4a_leave_one_out_summary.csv", index=False)
    fig_loo(d, ctx)
    H = S.history_arrays(ctx["base"])
    cells = regression_cells(ctx["base"], H, ctx["eng"])
    sc, sr = forecast_scenarios(ctx, H, cells)
    sc.to_csv(C.RES / "9-4b_forecast_scenarios.csv", index=False)
    sr[sr.geo_id.isin(ctx["focus"])].to_csv(C.RES / "9-4b_forecast_scenarios_focus_ranks.csv", index=False)
    wu, ru = forecast_uncertainty(ctx, H, cells)
    wu.to_csv(C.RES / "9-4c_forecast_uncertainty_win_shares.csv", index=False)
    ru.to_csv(C.RES / "9-4c_forecast_uncertainty_rank_probabilities.csv", index=False)
    n_reg = sum(len(c["rows"]) for c in cells.values())
    pd.DataFrame([dict(regression_cells=n_reg, imputed_cells_held_fixed=len(ctx["eng"].cities) * len(cells) - n_reg,
                       draws=C.FORECAST_DRAWS, sd_scales=";".join(map(str, C.FORECAST_SD_SCALES)), seed_offsets="401;402")]
                 ).to_csv(C.RES / "9-4c_setup.csv", index=False)
    normalisation(ctx).to_csv(C.RES / "9-4d_normalisation.csv", index=False)
    print("9.4 done")


if __name__ == "__main__":
    import s9_0_baseline
    main(s9_0_baseline.main())

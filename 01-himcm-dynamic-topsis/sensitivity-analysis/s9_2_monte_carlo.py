#!/usr/bin/env python3
"""9.2 Monte Carlo weight simulations.

Category weights ~ Dirichlet(alpha_total / 8 x 1) (mean 1/8 each) for alpha_total in {8, ..., 512}, 10,000 draws per
setting (one seed per setting). Within-category entropy weights stay as the dynamic model computed them at each step,
so criterion weight = W_k x w_{j|k}(t). The same draw is used at h = 5, 10, 15 and in the combined rule (mean closeness
over the three horizons), i.e. one student = one weight vector. Win shares carry Wilson 95% intervals.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from sa import config as C
from sa import model as M


def simulate(eng, alpha_total: float, n: int, seed_offset: int, mean=C.BASE_CAT) -> tuple[np.ndarray, dict]:
    g = C.rng(seed_offset)
    W = g.dirichlet(alpha_total * np.asarray(mean), size=n)
    Cl = {y: eng.closeness(y, W) for y in C.HORIZONS.values()}
    Cl[C.COMBINED] = np.mean([Cl[y] for y in C.HORIZONS.values()], axis=0)
    return W, Cl


def win_table(Cl: dict, eng, bt, alpha) -> pd.DataFrame:
    rows = []
    for r in C.RULES:
        n = len(Cl[r])
        win = np.bincount(Cl[r].argmax(1), minlength=len(eng.cities))
        top3 = np.zeros(len(eng.cities))
        np.add.at(top3, np.argsort(-Cl[r], 1)[:, :3].ravel(), 1)
        lead = eng.cities.index(M.leader(bt, r))
        for i in np.nonzero((win > 0) | (top3 > 0.05 * n))[0]:
            lo, hi = M.wilson(win[i], n)
            rows.append(dict(alpha_total=alpha, rule=r, geo_id=eng.cities[i], city=bt.city[eng.cities[i]], draws=n,
                             wins=int(win[i]), win_share=win[i] / n, ci_low=lo, ci_high=hi, top3_share=top3[i] / n,
                             is_baseline_leader=i == lead))
    return pd.DataFrame(rows)


def fig_winshare_bar(t: pd.DataFrame, ctx):
    import matplotlib.pyplot as plt
    C.apply_style()
    a = C.DIRICHLET_ALPHA_MAIN
    d = t[(t.alpha_total == a)]
    cities = [g for g in ctx["focus"] if d[d.geo_id == g].win_share.max() >= 0.005]
    others = d[~d.geo_id.isin(cities)]
    fig, axes = plt.subplots(1, 4, figsize=(C.FULL_W, 2.6), sharex=True, sharey=True)
    y = np.arange(len(cities) + 1)
    for ax, r in zip(axes, C.RULES):
        dr = d[d.rule == r].set_index("geo_id")
        vals = [dr.win_share.get(g, 0.0) for g in cities] + [others[others.rule == r].win_share.sum()]
        lo = [dr.ci_low.get(g, 0.0) for g in cities] + [np.nan]
        hi = [dr.ci_high.get(g, 0.0) for g in cities] + [np.nan]
        lead = M.leader(ctx["bt"], r)
        cols = [ctx["colors"][g] for g in cities] + [C.OTHER_GREY]
        bars = ax.barh(y, 100 * np.array(vals), color=cols, height=0.68, lw=0)
        for b, g in zip(bars, cities):
            if g == lead:
                b.set_edgecolor("black"); b.set_linewidth(1.1)
        ax.errorbar(100 * np.array(vals[:-1]), y[:-1], xerr=[100 * (np.array(vals[:-1]) - np.array(lo[:-1])),
                                                                100 * (np.array(hi[:-1]) - np.array(vals[:-1]))],
                    fmt="none", ecolor="black", elinewidth=0.7, capsize=1.6)
        for yi, v in zip(y, vals):
            ax.text(100 * max(v, hi[yi] if yi < len(hi) - 1 else v) + 2.5, yi, f"{100 * v:.0f}%" if v >= 0.005 else "<1%" if v > 0 else "0", va="center", fontsize=7.5)
        ax.set_title(C.rule_label(r, True), fontsize=8.5, fontweight="bold" if r == C.COMBINED else "normal")
        ax.grid(axis="x"); ax.set_axisbelow(True); ax.tick_params(axis="y", length=0)
        ax.set_xlim(0, 100); ax.set_xticks([0, 25, 50, 75])
    axes[0].set_yticks(y); axes[0].set_yticklabels([ctx["bt"].city[g] for g in cities] + ["All other cities"])
    axes[0].invert_yaxis()
    fig.supxlabel(f"Share of 10,000 Dirichlet weightings won (%), α$_{{total}}$ = {a}; bars: 95% Wilson CI; black outline = baseline #1",
                  fontsize=8, y=0.02)
    rec = ctx["focus"][0]
    s = d[(d.rule == C.COMBINED) & (d.geo_id == rec)].iloc[0]
    fig.suptitle(f"{ctx['bt'].city[rec].split(',')[0]} wins {100 * s.win_share:.0f}% of random weightings under the combined rule "
                 f"(top 3 in {100 * s.top3_share:.0f}%)", x=0.01, ha="left", fontsize=9.5)
    fig.subplots_adjust(left=0.165, right=0.985, top=0.80, bottom=0.17, wspace=0.12)
    C.save(fig, "fig_9-2_winshare-bar")
    plt.close(fig)


def fig_winshare_alpha(t: pd.DataFrame, ctx):
    import matplotlib.pyplot as plt
    C.apply_style()
    d = t[t.rule == C.COMBINED]
    cities = [g for g in ctx["focus"] if d[d.geo_id == g].win_share.max() >= 0.02]
    fig, ax = plt.subplots(figsize=(C.HALF_W, 2.6))
    rec = ctx["focus"][0]
    small = []
    for g in cities:
        s = d[d.geo_id == g].set_index("alpha_total").reindex(C.DIRICHLET_ALPHA)
        v = 100 * s.win_share.fillna(0)
        lw = 2.0 if g == rec else 1.1
        ax.fill_between(C.DIRICHLET_ALPHA, 100 * s.ci_low.fillna(0), 100 * s.ci_high.fillna(0), color=ctx["colors"][g], alpha=0.15, lw=0)
        line, = ax.plot(C.DIRICHLET_ALPHA, v, color=ctx["colors"][g], lw=lw, marker="o", ms=2.6,
                        label=ctx["bt"].city[g].split(",")[0])
        if v.max() < 10:
            small.append(line)
        elif v.iloc[-1] >= 10:
            ax.text(600, v.iloc[-1], ctx["bt"].city[g].split(",")[0], color=ctx["colors"][g], fontsize=8, va="center",
                    fontweight="bold" if g == rec else "normal")
        else:                                        # label at its peak
            k = int(np.argmax(v.to_numpy()))
            ax.text(C.DIRICHLET_ALPHA[k], v.iloc[k] + 3, ctx["bt"].city[g].split(",")[0], color=ctx["colors"][g],
                    fontsize=8, ha="center", va="bottom")
    if small:
        ax.legend(handles=small, loc="upper left", fontsize=7.5, title="< 10% at every \u03b1", title_fontsize=7.5,
                  handlelength=1.2, borderaxespad=0.2)
    ax.set_xscale("log", base=2); ax.set_xticks(C.DIRICHLET_ALPHA); ax.set_xticklabels(C.DIRICHLET_ALPHA)
    ax.minorticks_off(); ax.set_xlim(7, 2200)
    ax.axvline(C.DIRICHLET_ALPHA_MAIN, color="#BBBBBB", lw=0.6, ls=(0, (2, 2)), zorder=0)
    ax.set_ylim(0, 100); ax.grid(axis="y"); ax.set_axisbelow(True)
    ax.set_xlabel("Dirichlet concentration α$_{total}$ (log scale)\n← very different weights        near equal weights →", fontsize=8)
    ax.set_ylabel("Win share, combined rule (%)")
    s = d[d.geo_id == rec].set_index("alpha_total").win_share
    ax.set_title(f"{ctx['bt'].city[rec].split(',')[0]}'s lead grows as weights approach equal\n"
                 f"({100 * s.get(8, 0):.0f}% at α = 8, {100 * s.get(512, 0):.0f}% at α = 512)", fontsize=9, loc="left")
    fig.subplots_adjust(left=0.16, right=0.97, top=0.83, bottom=0.25)
    C.save(fig, "fig_9-2_winshare-vs-concentration")
    plt.close(fig)


def rank_probabilities(Cl, eng, bt, ctx, kmax=10):
    R = M.ranks_from(Cl[C.COMBINED])
    cities = [g for g in bt.sort_values(f"rank_{C.COMBINED}").index[:12]]
    rows = []
    for g in cities:
        i = eng.cities.index(g)
        row = dict(geo_id=g, city=bt.city[g], baseline_rank=int(bt.loc[g, f"rank_{C.COMBINED}"]),
                   median_rank=float(np.median(R[:, i])))
        for k in range(1, kmax + 1):
            row[f"P_rank_{k}"] = float((R[:, i] == k).mean())
        row[f"P_rank_gt_{kmax}"] = float((R[:, i] > kmax).mean())
        rows.append(row)
    return pd.DataFrame(rows)


def fig_rank_heatmap(rp: pd.DataFrame, ctx):
    import matplotlib.pyplot as plt
    C.apply_style()
    cols = [c for c in rp.columns if c.startswith("P_rank")]
    Z = 100 * rp[cols].to_numpy()
    fig, ax = plt.subplots(figsize=(C.FULL_W, 3.0))
    im = ax.imshow(Z, cmap="Blues", vmin=0, vmax=100, aspect="auto")
    for i in range(Z.shape[0]):
        for j in range(Z.shape[1]):
            if Z[i, j] >= 0.5:
                ax.text(j, i, f"{Z[i, j]:.0f}", ha="center", va="center", fontsize=7, color="white" if Z[i, j] > 55 else "black")
    ax.set_xticks(range(len(cols))); ax.set_xticklabels([c.replace("P_rank_gt_", ">").replace("P_rank_", "") for c in cols])
    ax.set_yticks(range(len(rp))); ax.set_yticklabels([f"{c} (baseline #{b})" for c, b in zip(rp.city, rp.baseline_rank)])
    ax.set_xlabel("Rank under the combined rule"); ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.01); cb.set_label("% of draws", fontsize=8); cb.outline.set_linewidth(0.4)
    ax.set_title(f"Rank probabilities over 10,000 Dirichlet weightings (α$_{{total}}$ = {C.DIRICHLET_ALPHA_MAIN})",
                 fontsize=9.5, loc="left")
    fig.tight_layout()
    C.save(fig, "fig_9-2_extra_rank-probability-heatmap", extra=True)
    plt.close(fig)


def main(ctx):
    eng, bt = ctx["eng"], ctx["bt"]
    tabs, stab = [], []
    for i, a in enumerate(C.DIRICHLET_ALPHA):
        W, Cl = simulate(eng, a, C.DIRICHLET_DRAWS, 200 + i)
        tabs.append(win_table(Cl, eng, bt, a))
        for r in C.RULES:
            lead = eng.cities.index(M.leader(bt, r))
            k = int((Cl[r].argmax(1) == lead).sum())
            lo, hi = M.wilson(k, len(W))
            R = M.ranks_from(Cl[r])
            stab.append(dict(alpha_total=a, rule=r, baseline_leader=bt.city[eng.cities[lead]], p_stays_first=k / len(W),
                             ci_low=lo, ci_high=hi, p_top3=float((R[:, lead] <= 3).mean()),
                             median_rank=float(np.median(R[:, lead]))))
        if a == C.DIRICHLET_ALPHA_MAIN:
            rp = rank_probabilities(Cl, eng, bt, ctx)
            rec = eng.cities.index(M.leader(bt, C.COMBINED))
            wins = Cl[C.COMBINED].argmax(1) == rec
            conv = []
            for n in [250, 500, 1000, 2000, 4000, 6000, 8000, 10000]:
                lo, hi = M.wilson(wins[:n].sum(), n)
                conv.append(dict(draws=n, win_share=wins[:n].mean(), ci_low=lo, ci_high=hi))
            pd.DataFrame(conv).to_csv(C.RES / "9-2_convergence.csv", index=False)
    t = pd.concat(tabs, ignore_index=True)
    t.to_csv(C.RES / "9-2_win_shares.csv", index=False)
    pd.DataFrame(stab).to_csv(C.RES / "9-2_baseline_leader_stability.csv", index=False)
    rp.to_csv(C.RES / "9-2_rank_probabilities_alpha64.csv", index=False)
    fig_winshare_bar(t, ctx); fig_winshare_alpha(t, ctx); fig_rank_heatmap(rp, ctx)
    print("9.2 done")


if __name__ == "__main__":
    import s9_0_baseline
    main(s9_0_baseline.main())

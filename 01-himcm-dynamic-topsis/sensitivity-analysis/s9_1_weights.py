#!/usr/bin/env python3
"""9.1 Sensitivity to the weights.

(a) One-at-a-time category sweep: category k's weight = m x 1/8 for m in [0, 2] (81 points); the other seven share
    the rest equally (proportional rescaling of equal weights). Within-category entropy weights stay as the model
    computed them at each step. Recorded: leader, baseline leader's rank, closeness and margin over the best rival.
(b) Entropy-weight perturbation: the COMPUTED within-category entropy weights of each step are multiplied by
    lognormal noise exp(sigma z - sigma^2/2) (mean 1), renormalised inside each category (category weights stay 1/8);
    noise is independent per criterion, step and draw. 5,000 draws per sigma in {5, 10, 20, 30%}.
(c) Dynamic vs frozen entropy weights: (i) the submitted model (weights recomputed from X(t) at every step) against
    (ii) the base-year (t = 0, 2026) weights held fixed while X(t) evolves. Same X(t), same TOPSIS.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, spearmanr

from sa import config as C
from sa import model as M


# ---------------------------------------------------------------------------------------------------- (a)
def oat_weights(k: int, m: np.ndarray) -> np.ndarray:
    cat = np.empty((len(m), 8))
    cat[:] = ((1 - m / 8) / 7)[:, None]
    cat[:, k] = m / 8
    return cat


def oat(ctx) -> pd.DataFrame:
    eng, bt = ctx["eng"], ctx["bt"]
    rows = []
    for r in C.RULES:
        lead = M.leader(bt, r)
        li = eng.cities.index(lead)
        for k, cat_name in enumerate(C.CATEGORIES):
            Cl = eng.closeness(r, oat_weights(k, C.OAT_GRID))
            R = M.ranks_from(Cl)
            rival = np.delete(Cl, li, axis=1).max(1)
            top = Cl.argmax(1)
            for i, m in enumerate(C.OAT_GRID):
                rows.append(dict(rule=r, category=cat_name, multiplier=m, category_weight=m / 8,
                                 leader=eng.cities[top[i]], leader_city=bt.city[eng.cities[top[i]]],
                                 baseline_leader_rank=int(R[i, li]), baseline_leader_C=Cl[i, li],
                                 margin=Cl[i, li] - rival[i], leader_changed=bool(top[i] != li)))
    return pd.DataFrame(rows)


def oat_summary(g: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (r, cat), d in g.groupby(["rule", "category"], sort=False):
        d = d.sort_values("multiplier")
        keep = ~d.leader_changed.to_numpy()
        i0 = int(np.argmin(np.abs(d.multiplier.to_numpy() - 1)))
        lo = i0
        while lo > 0 and keep[lo - 1]:
            lo -= 1
        hi = i0
        while hi < len(d) - 1 and keep[hi + 1]:
            hi += 1
        m = d.multiplier.to_numpy()
        rows.append(dict(rule=r, category=cat, margin_at_0=d.margin.iloc[0], margin_at_1=d.margin.iloc[i0],
                         margin_at_2=d.margin.iloc[-1], worst_rank=int(d.baseline_leader_rank.max()),
                         safe_multiplier_low=m[lo], safe_multiplier_high=m[hi],
                         safe_weight_low=m[lo] / 8, safe_weight_high=m[hi] / 8,
                         flips=bool(d.leader_changed.any()),
                         other_leaders="; ".join(dict.fromkeys(d.leader_city[d.leader_changed]))))
    return pd.DataFrame(rows)


def fig_tornado(s: pd.DataFrame, ctx):
    import matplotlib.pyplot as plt
    C.apply_style()
    order = (s[s.rule == C.COMBINED].assign(span=lambda d: (d.margin_at_2 - d.margin_at_0).abs())
             .sort_values("span").category.tolist())
    fig, axes = plt.subplots(1, 4, figsize=(C.FULL_W, 2.75), sharex=True, sharey=True)
    lo = min(s.margin_at_0.min(), s.margin_at_2.min()); hi = max(s.margin_at_0.max(), s.margin_at_2.max())
    pad = 0.05 * (hi - lo)
    for ax, r in zip(axes, C.RULES):
        d = s[s.rule == r].set_index("category").loc[order]
        y = np.arange(len(order))
        base = d.margin_at_1.iloc[0]
        for yi, (a, b) in enumerate(zip(d.margin_at_0, d.margin_at_2)):
            ax.barh(yi, a - base, left=base, height=0.62, color="#B9CFE4", lw=0)       # weight -> 0
            ax.barh(yi, b - base, left=base, height=0.62, color="#0072B2", lw=0)       # weight -> 2x
        ax.axvline(base, color="black", lw=0.8)
        ax.axvline(0, color="#D55E00", lw=0.8, ls=(0, (3, 2)))
        ax.set_yticks(y); ax.set_yticklabels([C.CAT_SHORT[c] for c in order])
        lead = ctx["bt"].city[M.leader(ctx["bt"], r)].split(",")[0]
        ax.set_title(f"{C.rule_label(r, True)}\n#1: {lead}", fontsize=8.5)
        ax.grid(axis="x"); ax.set_axisbelow(True)
        ax.tick_params(axis="y", length=0)
        ax.set_xlim(lo - pad, hi + pad)
    axes[0].text(-0.004, -0.15, "← loses #1", color="#D55E00", fontsize=8, ha="right", va="center")
    fig.supxlabel("Closeness margin of the baseline #1 city over the best rival", fontsize=8.5, y=0.03)
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color="#B9CFE4", label="category weight lowered to 0"),
                        Patch(color="#0072B2", label="category weight raised to 2× (0.25)"),
                        plt.Line2D([], [], color="black", lw=0.8, label="baseline (all weights 1/8)")],
               loc="upper center", ncol=3, bbox_to_anchor=(0.55, 0.93), fontsize=8)
    n_flip = s[s.rule == C.COMBINED].flips.sum()
    fig.suptitle(f"Doubling or removing one category can unseat the #1 city ({n_flip} of 8 categories, combined rule)",
                 x=0.01, ha="left", fontsize=9.5, y=0.995)
    fig.subplots_adjust(left=0.135, right=0.99, top=0.73, bottom=0.15, wspace=0.12)
    C.save(fig, "fig_9-1_tornado")
    plt.close(fig)


# ---------------------------------------------------------------------------------------------------- (b)
def perturb_within(within: np.ndarray, kidx: np.ndarray, sigma: float, n: int, g) -> np.ndarray:
    w = within * np.exp(sigma * g.standard_normal((n, len(within))) - sigma ** 2 / 2)
    tot = np.zeros((n, 8))
    for k in range(8):
        tot[:, k] = w[:, kidx == k].sum(1)
    return w / tot[:, kidx]


def entropy_perturbation(ctx) -> tuple[pd.DataFrame, pd.DataFrame]:
    eng, bt = ctx["eng"], ctx["bt"]
    rows, dist = [], []
    for li, sigma in enumerate(C.ENTROPY_NOISE):
        g = C.rng(100 + li)
        Cl = {}
        for y in C.HORIZONS.values():
            wi = perturb_within(eng.within[y], eng.kidx, sigma, C.ENTROPY_DRAWS, g)
            Cl[y] = eng.closeness_w(wi / 8, y)
        Cl[C.COMBINED] = np.mean([Cl[y] for y in C.HORIZONS.values()], axis=0)
        for r in C.RULES:
            R = M.ranks_from(Cl[r])
            b = bt[f"rank_{r}"].reindex(eng.cities).to_numpy()
            top3 = set(np.argsort(b)[:3])
            lead = int(np.argmin(b))
            win = Cl[r].argmax(1)
            t3 = np.argsort(-Cl[r], axis=1)[:, :3]
            rho = np.array([np.corrcoef(R[i], b)[0, 1] for i in range(len(R))])
            tau = np.array([kendalltau(R[i], b).statistic for i in range(len(R))])
            rows.append(dict(noise_sigma=sigma, rule=r, draws=len(R), top1_stability=float((win == lead).mean()),
                             top3_set_stability=float(np.mean([set(x) == top3 for x in t3])),
                             mean_spearman=rho.mean(), min_spearman=rho.min(), mean_kendall_tau=tau.mean(),
                             min_kendall_tau=tau.min(),
                             leader_rank_p95=float(np.percentile(R[:, lead], 95))))
            ws = pd.Series(win).map(lambda i: eng.cities[i]).value_counts() / len(win)
            for gid, share in ws.items():
                dist.append(dict(noise_sigma=sigma, rule=r, geo_id=gid, city=bt.city[gid], win_share=share))
    return pd.DataFrame(rows), pd.DataFrame(dist)


def fig_entropy_stability(t: pd.DataFrame):
    import matplotlib.pyplot as plt
    C.apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(C.FULL_W, 2.3))
    styles = {2031: ("#56B4E9", "o"), 2036: ("#0072B2", "s"), 2041: ("#000000", "^"), C.COMBINED: ("#D55E00", "D")}
    for r, (c, mk) in styles.items():
        d = t[t.rule == r]
        x = 100 * d.noise_sigma
        axes[0].plot(x, 100 * d.top1_stability, color=c, marker=mk, ms=3.5, lw=1.2, label=C.rule_label(r, True))
        axes[1].plot(x, d.mean_kendall_tau, color=c, marker=mk, ms=3.5, lw=1.2)
    axes[0].set_ylabel("Baseline #1 stays #1 (% of draws)"); axes[0].set_ylim(0, 102)
    axes[1].set_ylabel("Mean Kendall τ vs baseline")
    for ax in axes:
        ax.set_xlabel("Noise on within-category entropy weights (%)"); ax.set_xticks([5, 10, 20, 30]); ax.grid(axis="y")
    axes[0].legend(loc="lower left", ncol=2)
    fig.suptitle("Whole rankings barely move under entropy-weight noise; the #1 spot is less secure",
                 x=0.01, ha="left", fontsize=9.5)
    fig.tight_layout()
    C.save(fig, "fig_9-1_extra_entropy-noise-stability", extra=True)
    plt.close(fig)


# ---------------------------------------------------------------------------------------------------- (c)
def dynamic_vs_frozen(ctx):
    base, eng, bt = ctx["base"], ctx["eng"], ctx["bt"]
    frozen = {y: eng.within[C.BASE_YEAR] for y in eng.years}
    Cd = {y: eng.closeness(y, C.BASE_CAT)[0] for y in eng.years}
    Cf = {y: eng.closeness(y, C.BASE_CAT, frozen)[0] for y in eng.years}
    Cd[C.COMBINED] = np.mean([Cd[y] for y in C.HORIZONS.values()], axis=0)
    Cf[C.COMBINED] = np.mean([Cf[y] for y in C.HORIZONS.values()], axis=0)
    # cross-check against the repo's own "static 2026 weights" sensitivity scenario
    sens = base["sensitivity"]
    st = sens[sens.scenario.str.startswith("static 2026 weights")].set_index("year")
    for y in C.HORIZONS.values():
        assert eng.cities[int(Cf[y].argmax())] == st.winner[y], "frozen winner differs from the repo's static-weights scenario"
        rd, rf = M.ranks_from(Cd[y][None])[0], M.ranks_from(Cf[y][None])[0]
        assert abs(spearmanr(rd, rf).statistic - st.spearman_vs_primary[y]) < 1e-12
    full, traj, drift = [], [], []
    for r in eng.years + [C.COMBINED]:
        rd, rf = M.ranks_from(Cd[r][None])[0], M.ranks_from(Cf[r][None])[0]
        if r in C.RULES:
            full.append(pd.DataFrame({"rule": r, "geo_id": eng.cities, "city": bt.city.reindex(eng.cities).to_numpy(),
                                      "rank_dynamic": rd, "C_dynamic": Cd[r], "rank_frozen": rf, "C_frozen": Cf[r],
                                      "rank_change_frozen_minus_dynamic": rf - rd}))
        if r != C.COMBINED:
            traj.append(pd.DataFrame({"year": r, "t": r - C.BASE_YEAR, "geo_id": eng.cities, "C_dynamic": Cd[r],
                                      "C_frozen": Cf[r], "rank_dynamic": rd, "rank_frozen": rf}))
            wt = eng.within[r] / 8; w0 = eng.within[C.BASE_YEAR] / 8
            row = dict(year=r, t=r - C.BASE_YEAR, L1_overall=float(np.abs(wt - w0).sum()),
                       kendall_tau_dynamic_vs_frozen=kendalltau(rd, rf).statistic,
                       spearman_dynamic_vs_frozen=spearmanr(rd, rf).statistic,
                       leader_dynamic=bt.city[eng.cities[int(Cd[r].argmax())]],
                       leader_frozen=bt.city[eng.cities[int(Cf[r].argmax())]])
            for k, cat in enumerate(C.CATEGORIES):
                row[f"L1_{C.CAT_SHORT[cat]}"] = float(np.abs(wt - w0)[eng.kidx == k].sum())
            drift.append(row)
    full = pd.concat(full, ignore_index=True)
    summ = []
    for r in C.RULES:
        d = full[full.rule == r]
        ld, lf = d.loc[d.rank_dynamic.idxmin()], d.loc[d.rank_frozen.idxmin()]
        summ.append(dict(rule=r, leader_dynamic=ld.city, C_leader_dynamic=ld.C_dynamic, leader_frozen=lf.city,
                         C_leader_frozen=lf.C_frozen, recommendation_changes=ld.geo_id != lf.geo_id,
                         kendall_tau=kendalltau(d.rank_dynamic, d.rank_frozen).statistic,
                         mean_abs_rank_change=d.rank_change_frozen_minus_dynamic.abs().mean(),
                         max_abs_rank_change=int(d.rank_change_frozen_minus_dynamic.abs().max()),
                         top10_overlap=len(set(d.nsmallest(10, "rank_dynamic").geo_id) & set(d.nsmallest(10, "rank_frozen").geo_id))))
    return full, pd.DataFrame(summ), pd.concat(traj, ignore_index=True), pd.DataFrame(drift)


def dvf_cities(full: pd.DataFrame, ctx) -> list[str]:
    s = set(ctx["focus"])
    for r in C.RULES:
        d = full[full.rule == r]
        s |= set(d.nsmallest(5, "rank_dynamic").geo_id) | set(d.nsmallest(5, "rank_frozen").geo_id)
    return sorted(s, key=lambda g: ctx["bt"].loc[g, f"rank_{C.COMBINED}"])


def fig_dvf_rank(full: pd.DataFrame, ctx):
    import matplotlib.pyplot as plt
    C.apply_style()
    cities = dvf_cities(full, ctx)
    col = ctx["colors"]
    fig, axes = plt.subplots(1, 4, figsize=(C.FULL_W, 2.9), sharey=True)
    y = np.arange(len(cities))
    xmax = full[full.geo_id.isin(cities)][["rank_dynamic", "rank_frozen"]].max().max()
    for ax, r in zip(axes, C.RULES):
        d = full[full.rule == r].set_index("geo_id").loc[cities]
        for yi, g in enumerate(cities):
            c = col.get(g, C.OTHER_GREY)
            a, b = d.rank_dynamic[g], d.rank_frozen[g]
            ax.plot([a, b], [yi, yi], color=c, lw=1.0, alpha=0.8)
            ax.plot(b, yi, "o", mfc="white", mec=c, mew=1.0, ms=5.6, zorder=3)
            ax.plot(a, yi, "o", color=c, ms=3.6, zorder=4)
        ax.set_xscale("log"); ax.set_xlim(0.8, xmax * 1.35)
        ax.set_xticks([1, 2, 5, 10, 20, 50][: sum(np.array([1, 2, 5, 10, 20, 50]) <= xmax * 1.35)])
        ax.get_xaxis().set_major_formatter(plt.ScalarFormatter())
        ax.minorticks_off()
        ax.grid(axis="x"); ax.set_axisbelow(True)
        ld = d.rank_dynamic.idxmin(); lf = full[full.rule == r].set_index("geo_id").rank_frozen.idxmin()
        same = "same #1" if ld == lf else f"frozen #1: {ctx['bt'].city[lf].split(',')[0]}"
        ax.set_title(f"{C.rule_label(r, True)}\n({same})", fontsize=8.5)
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(y); axes[0].set_yticklabels([ctx["bt"].city[g] for g in cities]); axes[0].invert_yaxis()
    fig.supxlabel("Rank (log scale; 1 = best)", fontsize=8.5, y=0.03)
    fig.legend(handles=[plt.Line2D([], [], marker="o", ls="", color="#444444", ms=3.6, label="dynamic (entropy recomputed each step)"),
                        plt.Line2D([], [], marker="o", ls="", mfc="white", mec="#444444", ms=5.6, label="frozen (2026 weights held fixed)")],
               loc="upper center", ncol=2, bbox_to_anchor=(0.56, 0.925))
    tc = full[full.rule == C.COMBINED]
    same_all = all(full[full.rule == r].set_index("geo_id").rank_dynamic.idxmin() ==
                   full[full.rule == r].set_index("geo_id").rank_frozen.idxmin() for r in C.RULES)
    diff = [C.rule_label(r, True) for r in C.RULES if full[full.rule == r].set_index("geo_id").rank_dynamic.idxmin() !=
            full[full.rule == r].set_index("geo_id").rank_frozen.idxmin()]
    title = ("Recomputing entropy weights each step leaves the #1 city unchanged" if same_all else
             f"Dynamic vs frozen entropy weights: the #1 city differs only at {', '.join(diff)}")
    fig.suptitle(title, x=0.01, ha="left", fontsize=9.5, y=0.995)
    fig.subplots_adjust(left=0.165, right=0.99, top=0.72, bottom=0.15, wspace=0.1)
    C.save(fig, "fig_9-1_dynamic-vs-frozen-rank")
    plt.close(fig)


def fig_dvf_trajectory(traj: pd.DataFrame, ctx):
    import matplotlib.pyplot as plt
    C.apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(C.FULL_W, 2.6), sharey=True)
    for ax, (col, lab) in zip(axes, [("C_dynamic", "(a) Dynamic: entropy recomputed from X(t)"),
                                     ("C_frozen", "(b) Frozen: 2026 entropy weights held fixed")]):
        for g in ctx["focus"]:
            d = traj[traj.geo_id == g].sort_values("t")
            ax.plot(d.t, d[col], color=ctx["colors"][g], lw=1.6 if g == ctx["focus"][0] else 1.0)
        last = traj[traj.t == 15].set_index("geo_id")[col].loc[ctx["focus"]].sort_values()
        ys = list(last.values)
        for i in range(1, len(ys)):                          # spread direct labels
            ys[i] = max(ys[i], ys[i - 1] + 0.0085)
        for (g, v), yl in zip(last.items(), ys):
            ax.text(15.3, yl, ctx["bt"].city[g].split(",")[0], color=ctx["colors"][g], fontsize=7.5, va="center")
        for h in C.HORIZONS:
            ax.axvline(h, color="#BBBBBB", lw=0.6, ls=(0, (2, 2)), zorder=0)
        ax.set_xlim(0, 18.6); ax.set_xticks([0, 5, 10, 15])
        ax.set_xlabel("Years after 2026 (t)"); ax.set_title(lab, fontsize=8.5, loc="left")
        ax.grid(axis="y"); ax.set_axisbelow(True)
    axes[0].set_ylabel("TOPSIS closeness C")
    fig.suptitle("Leading cities' scores under dynamic and frozen entropy weights (t = 5, 10, 15 marked)",
                 x=0.01, ha="left", fontsize=9.5)
    fig.tight_layout()
    C.save(fig, "fig_9-1_extra_dynamic-vs-frozen-closeness", extra=True)
    plt.close(fig)


def fig_drift(drift: pd.DataFrame):
    import matplotlib.pyplot as plt
    C.apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(C.FULL_W, 2.5))
    pal = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#000000", "#999999"]
    for c, cat in zip(pal, C.CATEGORIES):
        axes[0].plot(drift.t, drift[f"L1_{C.CAT_SHORT[cat]}"], color=c, lw=1.1, label=C.CAT_SHORT[cat])
    axes[0].set_ylabel("L1 distance from 2026 weights"); axes[0].set_xlabel("Years after 2026 (t)")
    axes[0].legend(fontsize=7.5, ncol=2, loc="upper left")
    axes[0].set_ylim(0, 1.45 * max(drift[f"L1_{C.CAT_SHORT[c]}"].max() for c in C.CATEGORIES))
    axes[0].set_title("(a) Weight drift by category (effective weights)", fontsize=8.5, loc="left")
    axes[1].plot(drift.t, drift.kendall_tau_dynamic_vs_frozen, color="black", marker="o", ms=3, lw=1.1)
    axes[1].set_ylabel("Kendall τ, dynamic vs frozen ranking"); axes[1].set_xlabel("Years after 2026 (t)")
    axes[1].set_title("(b) Agreement of the two rankings", fontsize=8.5, loc="left")
    for ax in axes:
        ax.set_xticks([0, 5, 10, 15]); ax.grid(axis="y")
        for h in C.HORIZONS:
            ax.axvline(h, color="#BBBBBB", lw=0.6, ls=(0, (2, 2)), zorder=0)
    fig.suptitle(f"Dynamic weights drift steadily (total L1 = {drift.L1_overall.iloc[-1]:.2f} by t = 15) yet rankings stay close",
                 x=0.01, ha="left", fontsize=9.5)
    fig.tight_layout()
    C.save(fig, "fig_9-1_extra_weight-drift", extra=True)
    plt.close(fig)


def main(ctx):
    g = oat(ctx); g.to_csv(C.RES / "9-1a_oat_grid.csv", index=False)
    s = oat_summary(g); s.to_csv(C.RES / "9-1a_oat_summary.csv", index=False)
    fig_tornado(s, ctx)
    t, dist = entropy_perturbation(ctx)
    t.to_csv(C.RES / "9-1b_entropy_perturbation.csv", index=False)
    dist.to_csv(C.RES / "9-1b_entropy_perturbation_winners.csv", index=False)
    fig_entropy_stability(t)
    full, summ, traj, drift = dynamic_vs_frozen(ctx)
    full.to_csv(C.RES / "9-1c_dynamic_vs_frozen_all_cities.csv", index=False)
    summ.to_csv(C.RES / "9-1c_dynamic_vs_frozen_summary.csv", index=False)
    traj.to_csv(C.RES / "9-1c_closeness_trajectories.csv", index=False)
    drift.to_csv(C.RES / "9-1c_weight_drift.csv", index=False)
    fig_dvf_rank(full, ctx); fig_dvf_trajectory(traj, ctx); fig_drift(drift)
    print("9.1 done")


if __name__ == "__main__":
    import s9_0_baseline
    main(s9_0_baseline.main())

#!/usr/bin/env python3
"""9.3 Different student preferences.

Five personas (sa/config.PERSONAS) give explicit category-weight vectors over the model's eight categories; the
within-category entropy weights at each step stay as the dynamic model computed them. Each persona is run at
h = 5, 10, 15 and under the combined rule. Extras: (i) Dirichlet robustness around each persona
(alpha = 64 x persona vector, 10,000 draws); (ii) switching points along w(lambda) = (1 - lambda) Balanced + lambda Persona.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from sa import config as C
from sa import model as M


def persona_closeness(eng):
    return {p: {r: eng.closeness(r, v["w"])[0] for r in C.RULES} for p, v in C.PERSONAS.items()}


def persona_table(Pc, eng, bt) -> pd.DataFrame:
    rows = []
    for p, v in C.PERSONAS.items():
        row = dict(persona=p, high_priority=v["high"], rationale=v["why"],
                   **{f"w_{C.CAT_SHORT[c]}": round(float(x), 4) for c, x in zip(C.CATEGORIES, v["w"])},
                   emphasised_share=float(np.sort(v["w"])[::-1][:3 if v["high"].count(",") == 2 else 2].sum()) if p != "Balanced" else np.nan)
        for r in C.RULES:
            c = Pc[p][r]
            o = np.argsort(-c)
            row[f"winner_{r}"] = bt.city[eng.cities[o[0]]]
            row[f"C_winner_{r}"] = c[o[0]]
            row[f"runner_up_{r}"] = bt.city[eng.cities[o[1]]]
            row[f"margin_{r}"] = c[o[0]] - c[o[1]]
        rows.append(row)
    return pd.DataFrame(rows)


def rank_long(Pc, eng, bt) -> pd.DataFrame:
    rows = []
    for p in C.PERSONAS:
        for r in C.RULES:
            R = M.ranks_from(Pc[p][r][None])[0]
            rows.append(pd.DataFrame({"persona": p, "rule": r, "geo_id": eng.cities, "city": bt.city.reindex(eng.cities).to_numpy(),
                                      "closeness": Pc[p][r], "rank": R}))
    return pd.concat(rows, ignore_index=True)


def heat_cities(rl, ctx) -> list[str]:
    d = rl[rl.rule == C.COMBINED]
    s = set(ctx["focus"]) | set(d[d["rank"] <= 3].geo_id)
    return sorted(s, key=lambda g: ctx["bt"].loc[g, f"rank_{C.COMBINED}"])


def fig_heatmap(rl, ctx):
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm
    from matplotlib.patches import Rectangle
    C.apply_style()
    cities = heat_cities(rl, ctx)
    personas = list(C.PERSONAS)
    d = rl[rl.rule == C.COMBINED].pivot(index="geo_id", columns="persona", values="rank").loc[cities, personas]
    Z = d.to_numpy(float)
    fig, ax = plt.subplots(figsize=(C.FULL_W, 0.24 * len(cities) + 1.6))
    im = ax.imshow(Z, cmap="Blues_r", norm=LogNorm(vmin=1, vmax=max(60, Z.max())), aspect="auto")
    for i in range(Z.shape[0]):
        for j in range(Z.shape[1]):
            v = int(Z[i, j])
            ax.text(j, i, str(v), ha="center", va="center", fontsize=7.8, color="white" if v <= 4 else "black",
                    fontweight="bold" if v == 1 else "normal")
            if v == 1:
                ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec="black", lw=1.4))
    ax.set_xticks(range(len(personas)))
    ax.set_xticklabels([p + "\n" + C.PERSONAS[p]["high"].replace(", ", "\n").replace("none (equal)", "(equal 1/8)") for p in personas],
                       fontsize=8, va="bottom")
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(cities)))
    ax.set_yticklabels([ctx["bt"].city[g] for g in cities])
    for t, g in zip(ax.get_yticklabels(), cities):
        t.set_color(ctx["colors"].get(g, "black"))
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01, ticks=[1, 2, 5, 10, 20, 50])
    cb.ax.set_yticklabels(["1", "2", "5", "10", "20", "50"]); cb.set_label("Rank, combined rule (log)", fontsize=8)
    cb.outline.set_linewidth(0.4); cb.ax.invert_yaxis()
    winners = d.idxmin()
    n = winners.nunique()
    fig.suptitle(f"{len(personas)} student personas, {n} different #1 cities: the recommendation depends on priorities"
                 if n > 1 else "Every persona gets the same #1 city", x=0.01, ha="left", fontsize=9.5)
    fig.tight_layout()
    C.save(fig, "fig_9-3_persona-rank-heatmap")
    plt.close(fig)
    return winners


def robustness(eng, bt) -> pd.DataFrame:
    rows = []
    for i, (p, v) in enumerate(C.PERSONAS.items()):
        g = C.rng(300 + i)
        W = g.dirichlet(C.PERSONA_ALPHA * v["w"], size=C.PERSONA_DRAWS)
        Cl = {y: eng.closeness(y, W) for y in C.HORIZONS.values()}
        Cl[C.COMBINED] = np.mean([Cl[y] for y in C.HORIZONS.values()], axis=0)
        for r in C.RULES:
            rec = int(eng.closeness(r, v["w"])[0].argmax())
            win = Cl[r].argmax(1)
            k = int((win == rec).sum())
            lo, hi = M.wilson(k, len(W))
            alt = pd.Series(win[win != rec]).value_counts()
            rows.append(dict(persona=p, rule=r, alpha_total=C.PERSONA_ALPHA, draws=len(W), recommended=bt.city[eng.cities[rec]],
                             p_stays_first=k / len(W), ci_low=lo, ci_high=hi,
                             main_alternative=bt.city[eng.cities[alt.index[0]]] if len(alt) else "",
                             p_main_alternative=alt.iloc[0] / len(W) if len(alt) else 0.0))
    return pd.DataFrame(rows)


def switching(eng, bt) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, paths = [], []
    for p, v in C.PERSONAS.items():
        if p == "Balanced":
            continue
        L = C.LAMBDA_GRID
        W = (1 - L)[:, None] * C.BASE_CAT + L[:, None] * v["w"]
        for r in C.RULES:
            Cl = eng.closeness(r, W)
            win = Cl.argmax(1)
            ch = np.nonzero(win != win[0])[0]
            seq = list(dict.fromkeys(bt.city[eng.cities[i]] for i in win))
            rows.append(dict(persona=p, rule=r, winner_at_0=bt.city[eng.cities[win[0]]], winner_at_1=bt.city[eng.cities[win[-1]]],
                             first_switch_lambda=float(L[ch[0]]) if len(ch) else np.nan, sequence_of_winners=" -> ".join(seq)))
            if r == C.COMBINED:
                R = M.ranks_from(Cl)
                for j, g in enumerate(eng.cities):
                    if R[:, j].min() <= 5:
                        paths.append(pd.DataFrame({"persona": p, "lambda": L, "geo_id": g, "city": bt.city[g], "rank": R[:, j]}))
    return pd.DataFrame(rows), pd.concat(paths, ignore_index=True)


def fig_switching(paths, sw, ctx):
    import matplotlib.pyplot as plt
    C.apply_style()
    ps = [p for p in C.PERSONAS if p != "Balanced"]
    fig, axes = plt.subplots(1, 4, figsize=(C.FULL_W, 2.4), sharey=True)
    for ax, p in zip(axes, ps):
        d = paths[paths.persona == p]
        for g, dg in d.groupby("geo_id"):
            c = ctx["colors"].get(g, C.OTHER_GREY)
            ax.plot(dg["lambda"], dg["rank"], color=c, lw=1.5 if g in ctx["colors"] else 0.8)
        s = sw[(sw.persona == p) & (sw.rule == C.COMBINED)].iloc[0]
        if s.first_switch_lambda == s.first_switch_lambda:
            ax.axvline(s.first_switch_lambda, color="black", lw=0.6, ls=(0, (2, 2)))
            ax.text(s.first_switch_lambda + 0.03, 7.6, f"λ = {s.first_switch_lambda:.2f}", fontsize=7.5)
        ax.set_title(f"{p}\n#1 at λ = 1: {s.winner_at_1.split(',')[0]}", fontsize=8.2)
        ax.set_ylim(8, 0.5); ax.set_yticks([1, 3, 5, 7]); ax.set_xticks([0, 0.5, 1]); ax.grid(axis="y")
    axes[0].set_ylabel("Rank, combined rule")
    fig.supxlabel("λ: 0 = Balanced weights, 1 = persona weights", fontsize=8.5, y=0.02)
    fig.suptitle("Where the recommended city changes as weights move from Balanced to each persona", x=0.01, ha="left", fontsize=9.5)
    fig.subplots_adjust(left=0.08, right=0.99, top=0.74, bottom=0.2, wspace=0.1)
    C.save(fig, "fig_9-3_extra_switching-points", extra=True)
    plt.close(fig)


def main(ctx):
    eng, bt = ctx["eng"], ctx["bt"]
    Pc = persona_closeness(eng)
    t = persona_table(Pc, eng, bt); t.to_csv(C.RES / "9-3_personas.csv", index=False)
    rl = rank_long(Pc, eng, bt); rl.to_csv(C.RES / "9-3_persona_ranks_all_cities.csv", index=False)
    fig_heatmap(rl, ctx)
    cities = heat_cities(rl, ctx)
    rl[(rl.rule == C.COMBINED) & rl.geo_id.isin(cities)].pivot(index="city", columns="persona", values="rank")\
        .reindex([bt.city[g] for g in cities])[list(C.PERSONAS)].to_csv(C.RES / "9-3_persona_rank_heatmap_data.csv")
    robustness(eng, bt).to_csv(C.RES / "9-3_persona_robustness.csv", index=False)
    sw, paths = switching(eng, bt)
    sw.to_csv(C.RES / "9-3_switching_points.csv", index=False); paths.to_csv(C.RES / "9-3_switching_paths.csv", index=False)
    fig_switching(paths, sw, ctx)
    print("9.3 done")


if __name__ == "__main__":
    import s9_0_baseline
    main(s9_0_baseline.main())

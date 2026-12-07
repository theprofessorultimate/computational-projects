#!/usr/bin/env python3
"""EXTRA: heatmap of every effective entropy weight of the dynamic model, t = 1..15.

Effective weight of metric j at step t = 1/8 x w_{j|k}(t), with w_{j|k}(t) the entropy weight the model recomputed
from X(t) (read from the model run; sums to 1 over the 39 metrics at every step). 39 metrics > 30, so the figure is
a set of small multiples (one heatmap per category) on one shared logarithmic colour scale, plus a companion panel
with each category's total effective weight.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from sa import config as C

LABEL = {
    "eco_unemployment_rate": "Unemployment rate", "eco_epop_16_19": "Employment, ages 16-19",
    "eco_median_hh_income": "Median household income", "eco_poverty_rate": "Poverty rate",
    "eco_rent_pct_income": "Rent as % of income", "eco_home_value_to_income": "Home value / income",
    "hlt_uninsured_pct": "Uninsured %", "hlt_primary_care_per100k": "Primary care / 100k",
    "hlt_dentists_per100k": "Dentists / 100k", "hlt_mental_health_providers_per100k": "Mental health prov. / 100k",
    "hlt_preventable_hosp_stays": "Preventable hosp. stays", "hlt_premature_death_ypll": "Premature death (YPLL)",
    "edu_bachelors_plus_pct": "Bachelor's or higher %", "edu_hs_grad_plus_pct": "High-school grad %",
    "edu_teen_dropout_pct": "Teen dropout %", "edu_pupil_teacher_ratio": "Pupil-teacher ratio",
    "saf_violent_crime_per100k": "Violent crime / 100k", "saf_property_crime_per100k": "Property crime / 100k",
    "saf_traffic_fatalities_per100k": "Traffic deaths / 100k", "saf_owner_occupied_pct": "Owner-occupied %",
    "saf_same_house_1yr_pct": "Same house 1 yr %", "saf_vacancy_pct": "Vacancy %",
    "clm_air_pm2_5_annual_98th_percentile_24_hour": "PM2.5, 98th pct. 24-h", "clm_air_pm2_5_weighted_annual_mean": "PM2.5, annual mean",
    "yth_child_poverty_pct": "Child poverty %", "yth_high_school_enrollment_per_1000_residents": "HS enrolment / 1,000",
    "yth_households_children_pct": "Households w/ children %", "yth_median_age": "Median age",
    "yth_share_10_19_pct": "Share aged 10-19 %", "yth_share_15_19_pct": "Share aged 15-19 %",
    "trn_commute_bike_pct": "Bike commute %", "trn_commute_transit_pct": "Transit commute %",
    "trn_commute_walk_pct": "Walk commute %", "trn_households_no_vehicle_pct": "No-vehicle households %",
    "inv_library_spending_per_capita": "Library spending / cap.", "inv_parks_spending_per_capita": "Parks spending / cap.",
    "inv_safety_spending_per_capita": "Safety spending / cap.", "inv_total_spending_per_capita": "Total spending / cap.",
    "inv_transport_infrastructure_spending_per_capita": "Transport infra. / cap.",
}
STEPS = list(range(1, 16))


def data(base) -> pd.DataFrame:
    rows = []
    for t in STEPS:
        w = base["steps"][C.BASE_YEAR + t]["weights"]
        rows.append(w[["subcategory", "feature", "direction", "within_weight", "effective_weight"]].assign(t=t, year=C.BASE_YEAR + t))
    d = pd.concat(rows, ignore_index=True).rename(columns={"subcategory": "category"})
    d["metric"] = d.feature.map(LABEL)
    assert d.metric.notna().all()
    s = d.groupby("t").effective_weight.sum()
    assert np.allclose(s, 1, atol=1e-12), s
    return d[["t", "year", "category", "feature", "metric", "direction", "within_weight", "effective_weight"]]


def fig(d: pd.DataFrame):
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm
    from matplotlib.patches import Rectangle
    C.apply_style()
    left = C.CATEGORIES[:4]; right = C.CATEGORIES[4:]
    nrow = lambda cats: [d[(d.category == c) & (d.t == 1)].shape[0] for c in cats]
    gap = 1.6
    hl, hr = nrow(left), nrow(right)
    comp = sum(hl) + gap * 3 - sum(hr) - gap * 3 - 2.6
    fig = plt.figure(figsize=(C.FULL_W, 5.9))
    gl = fig.add_gridspec(len(left) * 2 - 1, 1, height_ratios=sum([[h, gap] for h in hl], [])[:-1],
                          left=0.215, right=0.455, top=0.835, bottom=0.075, hspace=0)
    gr = fig.add_gridspec(len(right) * 2 + 1, 1, height_ratios=sum([[h, gap] for h in hr[:-1]], []) + [hr[-1], 2.6] + [comp],
                          left=0.705, right=0.945, top=0.835, bottom=0.075, hspace=0)
    norm = LogNorm(vmin=3e-4, vmax=0.125)
    cmap = plt.get_cmap("YlGnBu")
    top = d.loc[d.effective_weight.idxmax()]; bot = d.loc[d.effective_weight.idxmin()]
    im = None
    for gs, cats in [(gl, left), (gr, right)]:
        for i, cat in enumerate(cats):
            ax = fig.add_subplot(gs[2 * i])
            p = d[d.category == cat].pivot(index="feature", columns="t", values="effective_weight")
            p = p.loc[[f for f in d[(d.category == cat) & (d.t == 1)].feature]]
            im = ax.imshow(p.to_numpy(), cmap=cmap, norm=norm, aspect="auto", interpolation="nearest")
            ax.set_yticks(range(len(p))); ax.set_yticklabels([LABEL[f] for f in p.index], fontsize=8)
            ax.set_xticks([0, 4, 9, 14])
            ax.set_xticklabels(["1", "5", "10", "15"] if i == len(cats) - 1 else [], fontsize=8)
            for x in (4, 9, 14):
                ax.add_patch(Rectangle((x - 0.5, -0.5), 1, len(p), fill=False, ec="black", lw=0.7))
            ax.tick_params(length=0)
            for s in ax.spines.values():
                s.set_visible(False)
            ax.set_title(f"{C.CAT_SHORT[cat]}", fontsize=8.5, loc="left", pad=2, fontweight="bold")
            for r, f in enumerate(p.index):              # t = 15 value printed at the right of each row
                v = p.loc[f, 15]
                ax.text(14.75, r, f" {v:.3f}" if v >= 0.001 else f" {v:.4f}", va="center", fontsize=8, color="#333333")
                for (rowv, lab) in ((top, "max"), (bot, "min")):
                    if f == rowv.feature:
                        ax.add_patch(Rectangle((rowv.t - 1.5, r - 0.5), 1, 1, fill=False, ec="#D55E00", lw=1.3))
            if i == 0:
                ax.text(15.2, -0.95, "t = 15", fontsize=8, ha="left", va="bottom", color="#333333")
        if cats is left:
            ax.set_xlabel("Years after 2026 (t)", fontsize=8.5)
    ax = fig.add_subplot(gr[-1])
    tot = d.groupby(["t", "category"]).effective_weight.sum().unstack()
    for c in C.CATEGORIES:
        ax.plot(tot.index, tot[c], color="#0072B2", lw=1.0)
    ax.set_ylim(0, 0.25); ax.set_yticks([0, 0.125]); ax.set_yticklabels(["0", "1/8"])
    ax.set_xticks([1, 5, 10, 15]); ax.set_xlim(1, 15); ax.grid(axis="y")
    ax.set_xlabel("Years after 2026 (t)", fontsize=8.5)
    ax.set_title("Category totals (each fixed at 1/8)", fontsize=8.5, loc="left", pad=2)
    cax = fig.add_axes([0.62, 0.925, 0.325, 0.013])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal", ticks=[0.001, 0.003, 0.01, 0.03, 0.1])
    cb.ax.set_xticklabels(["0.001", "0.003", "0.01", "0.03", "0.1"], fontsize=8); cb.outline.set_linewidth(0.4)
    cb.set_label("Effective weight in TOPSIS (log scale)", fontsize=8, labelpad=2)
    cb.ax.xaxis.set_label_position("top")
    fig.text(0.01, 0.935, f"Columns: t = 1..15 (boxed: t = 5, 10, 15); numbers at right: weight at t = 15.\n"
             f"Orange: largest weight ({LABEL[top.feature]}, t = {top.t}, {top.effective_weight:.3f}) and\n"
             f"smallest ({LABEL[bot.feature]}, t = {bot.t}, {bot.effective_weight:.4f}).",
             fontsize=8, va="center")
    fig.suptitle("Effective entropy weights recomputed at every time step (sum = 1 per step)", x=0.01, ha="left",
                 fontsize=9.5, y=0.997)
    C.save(fig, "fig_EXTRA_entropy_weight_heatmap", extra=True)
    plt.close(fig)


def main(ctx):
    d = data(ctx["base"])
    d.to_csv(C.RES / "extra_entropy_weight_heatmap_data.csv", index=False, float_format="%.8f")
    fig(d)
    print("extra heatmap done")


if __name__ == "__main__":
    import s9_0_baseline
    main(s9_0_baseline.main())

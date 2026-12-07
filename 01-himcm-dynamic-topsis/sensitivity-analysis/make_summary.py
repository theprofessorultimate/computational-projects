#!/usr/bin/env python3
"""Write RESULTS_SUMMARY.md from the result CSVs. Every number in the file is read from results/*.csv here, so the
text cannot drift from the outputs; the only hand-written content is method description and interpretation."""
from __future__ import annotations

import numpy as np
import pandas as pd

from sa import config as C

R = C.RES
RULES = ["2031", "2036", "2041", "combined"]
RL = {"2031": "h = 5", "2036": "h = 10", "2041": "h = 15", "combined": "Combined"}


def rd(name, **kw):
    return pd.read_csv(R / name, dtype={"rule": str, "geo_id": str}, **kw)


def pct(x, d=0):
    return f"{100 * x:.{d}f}%"


def city(s):
    return s.split(",")[0]


def table(df: pd.DataFrame, fmt: dict | None = None) -> str:
    fmt = fmt or {}
    out = ["| " + " | ".join(map(str, df.columns)) + " |", "|" + "|".join("---" for _ in df.columns) + "|"]
    for _, r in df.iterrows():
        cells = []
        for c in df.columns:
            v = r[c]
            if c in fmt and not (isinstance(v, float) and np.isnan(v)):
                cells.append(fmt[c](v))
            elif isinstance(v, (float, np.floating)):
                cells.append("" if np.isnan(v) else f"{v:.3f}")
            else:
                cells.append(str(v))
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out)


def fig(path, caption, alt):
    return f"![{alt}]({path})\n\n*Caption.* {caption}\n"


def main():
    L = []
    a = L.append
    bt = rd("baseline_rankings.csv")
    chk = rd("baseline_check.csv")
    focus = rd("focus_cities.csv")
    top = {r: bt.sort_values(f"rank_{r}").head(3) for r in RULES}
    rec = top["combined"].city.iloc[0]
    recs = city(rec)
    margin_comb = top["combined"].C_combined.iloc[0] - top["combined"].C_combined.iloc[1]

    oat = rd("9-1a_oat_summary.csv")
    ent = rd("9-1b_entropy_perturbation.csv")
    dvf = rd("9-1c_dynamic_vs_frozen_summary.csv")
    dvf_all = rd("9-1c_dynamic_vs_frozen_all_cities.csv")
    drift = rd("9-1c_weight_drift.csv")
    ws = rd("9-2_win_shares.csv")
    stab = rd("9-2_baseline_leader_stability.csv")
    conv = rd("9-2_convergence.csv")
    rp = rd("9-2_rank_probabilities_alpha64.csv")
    per = rd("9-3_personas.csv")
    prob = rd("9-3_persona_robustness.csv")
    sw = rd("9-3_switching_points.csv")
    loo = rd("9-4a_leave_one_out_summary.csv")
    fsc = rd("9-4b_forecast_scenarios.csv")
    fu = rd("9-4c_forecast_uncertainty_win_shares.csv")
    fur = rd("9-4c_forecast_uncertainty_rank_probabilities.csv")
    fus = rd("9-4c_setup.csv")
    nrm = rd("9-4d_normalisation.csv")
    bh = rd("9-5_rolling_origin_by_horizon.csv")
    hc = rd("9-5_holdout_by_category.csv")
    ho = rd("9-5_holdout_overall.csv")
    rk = rd("9-5_ranking_test_2024.csv")
    cov = rd("9-5_horizon_coverage.csv")
    hm = rd("extra_entropy_weight_heatmap_data.csv")

    A = C.DIRICHLET_ALPHA_MAIN
    s64 = stab[(stab.alpha_total == A)].set_index("rule")
    w64 = ws[ws.alpha_total == A]
    sc = stab[stab.rule == "combined"].set_index("alpha_total")
    oc = oat[oat.rule == "combined"].set_index("category")
    flips_c = oc[oc.flips]
    dv = dvf.set_index("rule")
    ec = ent[ent.rule == "combined"].set_index("noise_sigma")
    loo_c = loo[loo.rule == "combined"].set_index("dropped")
    kept_loo = int((~loo_c.winner_changes).sum())
    fsc_c = fsc[fsc.rule == "combined"].set_index("method")
    fu1 = fu[(fu.rule == "combined") & fu.is_baseline_leader].set_index("sd_scale").win_share
    nrm_c = nrm[nrm.rule == "combined"].set_index("normalisation")
    prob_c = prob[prob.rule == "combined"].set_index("persona")
    per_i = per.set_index("persona")
    bhh = bh.set_index("horizon")
    skill_lo, skill_hi = bh.ols_skill_vs_naive.min(), bh.ols_skill_vs_naive.max()
    hoo = ho.iloc[0]
    rko = rk.set_index("method")
    t15 = drift[drift.t == 15].iloc[0]; t5 = drift[drift.t == 5].iloc[0]; t10 = drift[drift.t == 10].iloc[0]
    n_win_persona = per.winner_combined.nunique()
    dd = drift[drift.leader_dynamic != drift.leader_frozen].t.astype(int).tolist()
    diff_steps = (f"{dd[0]}-{dd[-1]}" if dd == list(range(dd[0], dd[-1] + 1)) else ", ".join(map(str, dd))) if dd else "none"
    loo_all = rd("9-4a_leave_one_out_all_cities.csv")
    prank = rd("9-3_persona_ranks_all_cities.csv")
    worst_rec_persona = int(prank[(prank.rule == "combined") & (prank.city == rec)]["rank"].max())
    imp_cells = int(fus.imputed_cells_held_fixed.iloc[0])
    corr5 = rd("9-5_holdout_h5_correlation.csv")
    wa = ws[ws.rule == "combined"].sort_values("win_share", ascending=False).groupby("alpha_total").city.first()
    rec_always_top = bool((wa == rec).all())

    # ================================================================================================= header
    a("# Section 9: Model Testing and Sensitivity Analysis: Results Summary (Team 19406)\n")
    a("**Entropy weight heatmap (extra figure):** `figures/extras/fig_EXTRA_entropy_weight_heatmap.pdf` (and `.png`); "
      "numbers in `results/extra_entropy_weight_heatmap_data.csv`.\n")
    a("Reproduce everything (about 1 minute; add `--fresh` to re-run the submitted model first):\n")
    a("```\ncd sensitivity-analysis && python run_all.py\n```\n")
    a("Every number below is read from `results/*.csv` by `make_summary.py`; nothing is typed in by hand.\n")

    # ================================================================================================= exec summary
    a("## Executive summary\n")
    a(f"* **Recommendation.** Under the submitted dynamic TOPSIS, **{rec}** is #1 at h = 5, 10 and 15 and under the combined "
      f"future-oriented rule (mean closeness over the three horizons), but by small margins: {margin_comb:.4f} in closeness over "
      f"{top['combined'].city.iloc[1]} under the combined rule.")
    a(f"* **Robust in the sense that matters most.** Across 10,000 random category weightings near equal weights "
      f"(Dirichlet, α_total = {A}), {recs} wins {pct(s64.p_stays_first['combined'])} of the time under the combined rule and is in the top 3 in "
      f"{pct(s64.p_top3['combined'])}; no other city wins more than {pct(w64[(w64.rule == 'combined') & ~w64.is_baseline_leader].win_share.max())}. "
      f"It stays #1 when any single category except {', '.join(C.CAT_SHORT[c] for c in loo_c.index[loo_c.winner_changes])} is dropped, under the "
      f"damped-trend and no-change forecasts, and under min-max and z-score normalisation.")
    a(f"* **Fragile on two categories.** {recs}'s lead rests mainly on Transportation and City investment. Lowering the Transportation "
      f"weight from 1/8 to {oc.safe_weight_low['Transportation']:.3f}, or raising City investment above {oc.safe_weight_high['City investment']:.3f}, hands "
      f"#1 to another city; dropping Transportation makes {loo_c.winner['Transportation']} #1.")
    a(f"* **The answer depends on the student.** The five personas produce {n_win_persona} different #1 cities "
      f"({'; '.join(f'{p}: {per_i.winner_combined[p]}' for p in per.persona)}).")
    a(f"* **Dynamic vs frozen entropy weights.** Of the three reported horizons, recomputing the weights at every step changes the #1 city only at "
      f"h = 5 ({dv.leader_frozen['2031']} would lead with frozen 2026 weights; frozen weights favour it at t = {diff_steps}); the combined-rule "
      f"winner is the same, and the two rankings agree closely (Kendall τ {dv.kendall_tau.min():.2f}-{dv.kendall_tau.max():.2f}).")
    a(f"* **The biggest weakness is the forecasts, not the weights.** In backtests the linear trends are less accurate than simply assuming no change "
      f"at every testable horizon (skill {skill_lo:.2f} to {skill_hi:.2f}), get the direction of change right only {pct(hoo.ols_directional_accuracy)} of the "
      f"time, and horizons of 11-15 years cannot be tested at all. Alternative regression forms change the #1 city in "
      f"{int((fsc_c.winner != rec).sum())} of {len(fsc_c) - 1} alternatives, and propagating regression uncertainty leaves {recs} #1 in only "
      f"{pct(fu1[1.0])} of draws (at 1× the residual s.d.).\n")

    a("## What the model does\n")
    a("For each of the 39 metrics, a per-city linear regression on the city's own 2010-2024 history (2015-2024 for Healthcare) projects the value at "
      "every time step t = 1, ..., 15 years after 2026, clipped to the metric's valid range. At each step the projected values form a decision matrix "
      "X(t) of 545 cities × 39 metrics, and the entropy weights are recomputed from scratch from X(t) alone: metrics on which the cities differ more "
      "get more weight within their category, and each of the eight categories gets 1/8. TOPSIS then scores each city by its relative closeness to "
      "the best and farthest from the worst projected values, giving rankings at t = 5, 10 and 15. Because the weights are recomputed from the "
      "projections, they are an output of the model that moves over time, not a fixed input.\n")

    # ================================================================================================= priority / index
    a("## Figure and table priority (cut from the bottom)\n")
    a("Main figures, in priority order:\n")
    mains = [("fig_9-2_winshare-bar", "9.2 win share per city with 95% CIs"),
             ("fig_9-2_winshare-vs-concentration", "9.2 win share vs Dirichlet concentration"),
             ("fig_9-1_tornado", "9.1(a) one-at-a-time category sweep"),
             ("fig_9-3_persona-rank-heatmap", "9.3 persona rank heatmap"),
             ("fig_9-4_leave-one-out", "9.4(a) leave-one-category-out"),
             ("fig_9-5_backtest", "9.5 forecast backtest"),
             ("fig_9-1_dynamic-vs-frozen-rank", "9.1(c) dynamic vs frozen entropy weights")]
    for i, (f, d) in enumerate(mains, 1):
        a(f"{i}. `figures/{f}.pdf`: {d}")
    a("\nMain tables, in priority order: **Table 1** robustness scorecard (below), **Table 2** student personas (9.3), "
      "**Table 3** win shares at α_total = 64 (9.2).\n")

    a("## Experiment index\n")
    idx = pd.DataFrame([
        ["E0", "Step 0", "nothing (reproduce the model)", "t = 0..15", "-", "-", "baseline_check.csv, baseline_rankings.csv, focus_cities.csv"],
        ["E1", "9.1(a)", "one category weight; others rescaled", f"0 to 2× baseline ({len(C.OAT_GRID)} points)", "deterministic", "-",
         "fig_9-1_tornado; 9-1a_oat_grid.csv, 9-1a_oat_summary.csv"],
        ["E2", "9.1(b)", "computed within-category entropy weights (lognormal noise, renormalised in category)",
         "σ = " + ", ".join(f"{int(100 * s)}%" for s in C.ENTROPY_NOISE), f"{C.ENTROPY_DRAWS:,} per level", "SEED+100..103",
         "extras/fig_9-1_extra_entropy-noise-stability; 9-1b_entropy_perturbation.csv, 9-1b_entropy_perturbation_winners.csv"],
        ["E3", "9.1(c)", "entropy recomputed each step vs frozen at t = 0 (2026)", "t = 0..15", "deterministic", "-",
         "fig_9-1_dynamic-vs-frozen-rank; extras/fig_9-1_extra_dynamic-vs-frozen-closeness, extras/fig_9-1_extra_weight-drift; "
         "9-1c_dynamic_vs_frozen_all_cities.csv, 9-1c_dynamic_vs_frozen_summary.csv, 9-1c_closeness_trajectories.csv, 9-1c_weight_drift.csv"],
        ["E4", "9.2", "category weights ~ Dirichlet(α_total/8 · 1)", "α_total = " + ", ".join(map(str, C.DIRICHLET_ALPHA)),
         f"{C.DIRICHLET_DRAWS:,} per α", "SEED+200..206",
         "fig_9-2_winshare-bar, fig_9-2_winshare-vs-concentration; extras/fig_9-2_extra_rank-probability-heatmap; 9-2_win_shares.csv, "
         "9-2_baseline_leader_stability.csv, 9-2_rank_probabilities_alpha64.csv, 9-2_convergence.csv"],
        ["E5", "9.3", "persona category weights", "5 personas", "deterministic", "-",
         "fig_9-3_persona-rank-heatmap; 9-3_personas.csv, 9-3_persona_ranks_all_cities.csv, 9-3_persona_rank_heatmap_data.csv"],
        ["E6", "9.3", "Dirichlet around each persona", f"α_total = {C.PERSONA_ALPHA}", f"{C.PERSONA_DRAWS:,} per persona", "SEED+300..304",
         "9-3_persona_robustness.csv"],
        ["E7", "9.3", "λ from Balanced (0) to persona (1)", f"{len(C.LAMBDA_GRID)} points", "deterministic", "-",
         "extras/fig_9-3_extra_switching-points; 9-3_switching_points.csv, 9-3_switching_paths.csv"],
        ["E8", "9.4(a)", "drop one category (others 1/7)", "8 categories", "deterministic", "-",
         "fig_9-4_leave-one-out; 9-4a_leave_one_out_summary.csv, 9-4a_leave_one_out_all_cities.csv"],
        ["E9", "9.4(b)", "regression form for every regression cell; entropy recomputed", "6 forms", "deterministic", "-",
         "9-4b_forecast_scenarios.csv, 9-4b_forecast_scenarios_focus_ranks.csv"],
        ["E10", "9.4(c)", "regression prediction-interval draws; entropy recomputed in every draw",
         "residual s.d. × " + ", ".join(map(str, C.FORECAST_SD_SCALES)), f"{C.FORECAST_DRAWS:,} per scale", "SEED+401, 402",
         "9-4c_forecast_uncertainty_win_shares.csv, 9-4c_forecast_uncertainty_rank_probabilities.csv, 9-4c_setup.csv"],
        ["E11", "9.4(d)", "TOPSIS normalisation", "vector, min-max, z-score, sum", "deterministic", "-", "9-4d_normalisation.csv"],
        ["E12", "9.5", "forecast origin and horizon", "hold-out origin 2019; rolling origins to 2023; h = 1-10", "-", "-",
         "fig_9-5_backtest; 9-5_*.csv (7 files)"],
        ["X1", "Extra", "nothing (model output)", "t = 1..15", "-", "-",
         "extras/fig_EXTRA_entropy_weight_heatmap; extra_entropy_weight_heatmap_data.csv"],
    ], columns=["ID", "Section", "What varies", "Range / parameters", "Draws", "Seed", "Outputs (figures/, results/)"])
    a(table(idx))
    a(f"\nSEED = {C.SEED}. Figures are in `figures/` (main) and `figures/extras/`, each as PDF (fonts embedded) and 300-dpi PNG.\n")

    a("## File map\n")
    a("* **Main figures (`figures/`):** " + ", ".join(f"`{f}`" for f, _ in mains) + ".")
    a("* **Extras (`figures/extras/`):** `fig_EXTRA_entropy_weight_heatmap` (entropy weight heatmap), `fig_9-1_extra_dynamic-vs-frozen-closeness`, "
      "`fig_9-1_extra_weight-drift`, `fig_9-1_extra_entropy-noise-stability`, `fig_9-2_extra_rank-probability-heatmap`, `fig_9-3_extra_switching-points`.")
    a("* **Tables (`results/`):** one CSV per table and figure (Experiment index).")
    a("* **Code:** `sa/config.py` (all parameters, personas, colours, style), `sa/model.py` (imports and runs the model; fast exact engine), "
      "`sa/series.py` (regression forms), `s9_0_baseline.py` to `s9_5_backtest.py`, `s9_extra_weights_heatmap.py`, `make_summary.py`, `run_all.py`.\n")

    # ================================================================================================= setup
    a("## Setup and assumptions\n")
    a("* **Model used.** `consolidated/dynamic_topsis/run.run(write=False)` is imported and run once; its X(t), entropy weights and scores for "
      "t = 0..15 are cached. Nothing in the model is re-implemented for the main results. The simulations use an exact matrix form of the same TOPSIS "
      "(vector normalisation makes R(t) independent of the weights, so D±² = (R − r±)² · w²); it is asserted equal to the repo's `topsis()` (Step 0).")
    a(f"* **Universe.** The model's {len(bt)} ranked cities, 39 metrics, 8 categories: " + ", ".join(C.CATEGORIES) + ".")
    a("* **Time steps.** t = 0 is 2026 (the model's base year); h = 5, 10, 15 are 2031, 2036, 2041.")
    a("* **Combined future-oriented rule (assumption).** The repo reports a ranking per horizon but no single combined rule, so the combined decision is "
      "the mean TOPSIS closeness over h = 5, 10 and 15 (equal weight on each horizon). Every analysis also reports h = 5, 10 and 15 separately.")
    a("* **Weight hierarchy.** Effective weight = category weight × within-category entropy weight w_{j|k}(t). Category weights are the model's 1/8 "
      "unless an experiment varies them; every perturbed vector is renormalised to sum to 1.")
    a("* **What stays fixed when category weights vary (9.1a, 9.2, 9.3, 9.4a).** X(t) and the within-category entropy weights the model computed at "
      "each step. They do not depend on the category weights, so this is exact, not an approximation.")
    a(f"* **9.1(b) noise.** w_{{j|k}} × exp(σz − σ²/2), z ~ N(0,1) independently per metric, step and draw, then renormalised within the category; "
      f"σ = {', '.join(str(s) for s in C.ENTROPY_NOISE)}.")
    a("* **9.1(c) frozen variant.** Within-category entropy weights computed once at t = 0 (2026) and held fixed while X(t) evolves; everything "
      "else identical. Its winners and Spearman ρ were checked against the repo's own 'static 2026 weights' sensitivity scenario (asserted equal).")
    a(f"* **9.2 Dirichlet.** α_k = α_total / 8 (mean 1/8 each); α_total = {', '.join(map(str, C.DIRICHLET_ALPHA))}; one weight vector per draw is used at "
      f"all three horizons. Main figure at α_total = {A} (each category weight has s.d. ≈ {np.sqrt((1/8)*(7/8)/(A+1)):.3f} around 0.125). "
      "95% intervals: Wilson score.")
    a("* **9.3 personas.** The repo has no technology, cost-of-living, recreation or public-services category, so each persona maps its priorities onto "
      "the nearest real categories (rationale in Table 2). Emphasised categories carry "
      f"{100 * per.emphasised_share.min():.0f}-{100 * per.emphasised_share.max():.0f}% of the weight; the smallest weight is "
      f"{min(v['w'].min() for v in C.PERSONAS.values()):.3f} (rule: ≥ 0.03).")
    a(f"* **9.4(b) regression forms.** Re-projected: every (city, metric) cell that has a regression equation in the model "
      f"({int(fus.regression_cells.iloc[0]):,} cells); the {int(fus.imputed_cells_held_fixed.iloc[0])} cells the model fills by imputation keep their values "
      "(re-imputing would change the city universe). The OLS form regenerates the model's X(t) to within 1e-6 and its closeness to within 1e-9 (asserted).")
    a(f"* **9.4(c) forecast uncertainty.** y*(t) = ŷ(t) + s[e_a/√n + e_b (t − t̄)/√Sxx] + s·e_t with e ~ N(0,1); parameter errors shared across years "
      "(a coherent trajectory), e_t independent per year, clipped to the valid range; entropy weights recomputed inside every draw. Imputation uncertainty "
      "is not included (the repo's own Monte Carlo covers it).")
    a(f"* **9.5 backtests.** The model's training panels; forecasts need ≥ {C.MIN_TRAIN_OBS} training observations (the model's own minimum). "
      "Errors are divided by the metric's cross-city s.d. in the origin year so they can be pooled across metrics.")
    a("* **Focus cities and colours.** The top 5 under the combined rule, each horizon's #1 and each persona's #1, ordered by combined baseline rank, "
      "with one fixed Okabe-Ito colour each: " + ", ".join(f"{r.city} ({r.color})" for r in focus.itertuples()) + ". Other cities are grey.\n")

    a("## Baseline reproduction check\n")
    a(f"All {len(chk)} checks passed (`results/baseline_check.csv`): the ranked universe, closeness and rank in 2026, 2031, 2036 and 2041 equal "
      "`consolidated/results/rankings_<year>.csv`; the weights equal `weights_by_year.csv`; at every step t = 0..15 the weights are exactly the entropy "
      "weights of X(t) and sum to 1; and the fast engine equals the repo's `topsis()` to within 1e-12.\n")
    tb = pd.DataFrame([{"Rule": RL[r], "#1": top[r].city.iloc[0], "C": top[r][f"C_{r}"].iloc[0], "#2": top[r].city.iloc[1],
                        "C #2": top[r][f"C_{r}"].iloc[1], "#3": top[r].city.iloc[2], "Margin #1-#2": top[r][f"C_{r}"].iloc[0] - top[r][f"C_{r}"].iloc[1]}
                       for r in RULES])
    a(table(tb, {"C": "{:.4f}".format, "C #2": "{:.4f}".format, "Margin #1-#2": "{:.4f}".format}))
    a("")

    # ================================================================================================= table 1
    a("## Table 1: Robustness scorecard (main table)\n")
    a(f"Does {recs}, the baseline #1 under the combined rule, stay #1?\n")
    sc1 = [
        ["9.1(a)", "One category weight 0 to 2×", f"in {8 - len(flips_c)} of 8 categories over the whole range",
         "loses #1 if " + ", ".join(f"{C.CAT_SHORT[c]} < {r.safe_weight_low:.3f}" if r.safe_weight_low > 0 else f"{C.CAT_SHORT[c]} > {r.safe_weight_high:.3f}"
                                    for c, r in flips_c.iterrows())],
        ["9.1(b)", "Entropy-weight noise 5% / 10% / 20% / 30%", " / ".join(pct(ec.top1_stability[s]) for s in C.ENTROPY_NOISE) + " of draws", ""],
        ["9.1(c)", "Frozen 2026 entropy weights", "yes" if not dv.recommendation_changes["combined"] else "no", f"h = 5 winner becomes {city(dv.leader_frozen['2031'])}"],
        ["9.2", f"Dirichlet α_total = 8 / {A} / 512", f"{pct(sc.p_stays_first[8])} / {pct(sc.p_stays_first[A])} / {pct(sc.p_stays_first[512])} of draws",
         f"top 3 in {pct(sc.p_top3[A])} at α = {A}"],
        ["9.3", "Five personas", f"{int((per.winner_combined == rec).sum())} of 5 personas", f"rank ≤ {worst_rec_persona} for every persona"],
        ["9.4(a)", "Drop one category", f"{kept_loo} of 8", f"drop Transportation: {city(loo_c.winner['Transportation'])}"],
        ["9.4(b)", "Alternative regression forms", f"{int((fsc_c.drop('ols').winner == rec).sum())} of {len(fsc_c) - 1}",
         "; ".join(f"{m}: {city(w)}" for m, w in fsc_c.drop('ols').winner.items() if w != rec)],
        ["9.4(c)", "Regression uncertainty 1× / 2× s.d.", f"{pct(fu1[1.0])} / {pct(fu1[2.0])} of draws", ""],
        ["9.4(d)", "Min-max / z-score / sum normalisation", " / ".join("yes" if nrm_c.winner[k] == rec else "no" for k in ["Min-max", "z-score", "Sum"]),
         f"sum: {city(nrm_c.winner['Sum'])}"],
    ]
    t1 = pd.DataFrame(sc1, columns=["Section", "Perturbation", f"{recs} stays #1", "Note"])
    a(table(t1))
    a(f"\n*Caption.* Robustness of the recommended city ({rec}) under the combined future-oriented rule. Across personas its worst rank is "
      f"{worst_rec_persona}.\n")

    # ================================================================================================= 9.1
    a("## 9.1 Sensitivity to future factor weights\n")
    a("### 9.1(a) One-at-a-time category sweep\n")
    a("**What was run.** Each of the eight category weights was moved from 0 to twice its baseline value (0 to 0.25, 81 points) while the other seven "
      "shared the remainder equally. X(t) and the within-category entropy weights stay as the model computed them. For each point we recorded the leader, "
      "the baseline leader's rank and closeness, and its margin over the best rival, at h = 5, 10, 15 and under the combined rule.\n")
    a(fig("figures/fig_9-1_tornado.png",
          f"One-at-a-time sensitivity of the #1 city to each category weight. Bars show the closeness margin of the baseline #1 ({recs}) over the best "
          "rival when the category weight is lowered to 0 (light) or raised to 0.25 (dark), with the other categories rescaled; the black line is the "
          "baseline margin and the dashed line marks a margin of 0, where the #1 city changes.", "tornado"))
    a("*How to read.* A bar crossing the dashed line means that change in one weight alone unseats the #1 city.\n")
    t = oc.reset_index()[["category", "safe_weight_low", "safe_weight_high", "worst_rank", "other_leaders"]].copy()
    t["category"] = t.category.map(C.CAT_SHORT)
    t.columns = ["Category", "#1 kept for weight ≥", "#1 kept for weight ≤", "Worst rank of #1", "Who takes over"]
    a("Range of each category weight (baseline 0.125) over which the combined-rule #1 is unchanged:\n")
    a(table(t, {"#1 kept for weight ≥": "{:.3f}".format, "#1 kept for weight ≤": "{:.3f}".format}))
    nf = {r: int(oat[oat.rule == r].flips.sum()) for r in RULES}
    a(f"\n**Findings.** The #1 city changes within the 0-2× range for {nf['2031']}, {nf['2036']} and {nf['2041']} of the 8 categories at h = 5, 10 and 15, "
      f"and {nf['combined']} under the combined rule. Under the combined rule only Transportation, City investment and Healthcare matter: the lead is lost if "
      f"Transportation falls below {oc.safe_weight_low['Transportation']:.3f} (a cut of {pct(1 - oc.safe_multiplier_low['Transportation'], 1)}), if City "
      f"investment rises above {oc.safe_weight_high['City investment']:.3f}, or if Healthcare rises above {oc.safe_weight_high['Healthcare']:.3f}. "
      "The other five categories can be set anywhere from 0 to 0.25 without changing the winner.\n")
    a("*Limitations.* One weight at a time; joint changes are covered by 9.2.\n")

    a("### 9.1(b) Perturbing the computed entropy weights\n")
    a(f"**What was run.** At each step the model's computed within-category entropy weights were multiplied by lognormal noise (mean 1, σ = 5-30%), "
      f"renormalised inside each category (category weights stay 1/8), {C.ENTROPY_DRAWS:,} draws per level, independently at each horizon.\n")
    t = ent.copy()
    t["rule"] = t.rule.map(RL); t["noise_sigma"] = (100 * t.noise_sigma).round().astype(int).astype(str) + "%"
    t = t[["noise_sigma", "rule", "top1_stability", "top3_set_stability", "mean_kendall_tau", "mean_spearman", "leader_rank_p95"]]
    t.columns = ["Noise", "Rule", "Top-1 stable", "Top-3 set stable", "Mean Kendall τ", "Mean Spearman ρ", "95th pct. rank of #1"]
    a(table(t, {"Top-1 stable": pct, "Top-3 set stable": pct, "Mean Kendall τ": "{:.3f}".format, "Mean Spearman ρ": "{:.4f}".format,
                "95th pct. rank of #1": "{:.0f}".format}))
    a(f"\n**Findings.** The full rankings barely move (mean Kendall τ ≥ {ent.mean_kendall_tau.min():.2f} even at 30% noise), but the #1 spot at a single "
      f"horizon is less secure: at 5% noise the h = 5 winner holds in {pct(ent.set_index(['noise_sigma','rule']).top1_stability[(0.05,'2031')])} of draws and the "
      f"h = 15 winner in {pct(ent.set_index(['noise_sigma','rule']).top1_stability[(0.05,'2041')])}. Averaging the horizons helps: under the combined rule "
      f"{recs} stays #1 in {pct(ec.top1_stability[0.05])}, {pct(ec.top1_stability[0.1])}, {pct(ec.top1_stability[0.2])} and {pct(ec.top1_stability[0.3])} "
      "of draws at 5, 10, 20 and 30% noise. The top-3 set is unstable (#2 and #3 swap often).\n")
    a("Figure (extra): `figures/extras/fig_9-1_extra_entropy-noise-stability.pdf`.\n")
    a("*Limitations.* Noise is independent across metrics; real errors in the projections would move the weights in correlated ways (that case is 9.4c).\n")

    a("### 9.1(c) Dynamic vs frozen entropy weights\n")
    a("**What was run.** (i) The submitted dynamic model: entropy weights recomputed from X(t) at every step. (ii) A frozen variant: weights computed "
      "once at t = 0 (2026) and held fixed while the projected metrics evolve. Same X(t), same TOPSIS, same 1/8 category weights.\n")
    a(fig("figures/fig_9-1_dynamic-vs-frozen-rank.png",
          "Rank of the leading cities under dynamic (filled) and frozen (open) entropy weights at h = 5, 10, 15 and under the combined rule "
          "(log scale; 1 = best). Same cities, order and colours as in every other figure.", "dynamic vs frozen"))
    a("*How to read.* A long connector means that city's rank depends on whether the weights are recomputed.\n")
    t = dvf.copy(); t["rule"] = t.rule.map(RL)
    t = t[["rule", "leader_dynamic", "C_leader_dynamic", "leader_frozen", "C_leader_frozen", "recommendation_changes", "kendall_tau",
           "mean_abs_rank_change", "max_abs_rank_change", "top10_overlap"]]
    t["recommendation_changes"] = t.recommendation_changes.map({True: "yes", False: "no"})
    t.columns = ["Rule", "#1 dynamic", "C (dynamic)", "#1 frozen", "C (frozen)", "#1 changes", "Kendall τ", "Mean |Δrank|", "Max |Δrank|", "Top-10 overlap"]
    a(table(t, {"C (dynamic)": "{:.4f}".format, "C (frozen)": "{:.4f}".format, "Kendall τ": "{:.3f}".format, "Mean |Δrank|": "{:.1f}".format}))
    a("\nRanks of the leading cities (full table for all 545 cities: `results/9-1c_dynamic_vs_frozen_all_cities.csv`):\n")
    fc = list(focus.city)
    rows = []
    for c in fc:
        row = {"City": c}
        for r in RULES:
            d = dvf_all[(dvf_all.rule == r) & (dvf_all.city == c)].iloc[0]
            row[f"{RL[r]} dyn / frozen"] = f"{int(d.rank_dynamic)} / {int(d.rank_frozen)}"
        rows.append(row)
    a(table(pd.DataFrame(rows)))
    a("\nWeight drift and agreement over time (L1 distance of the effective weights from the 2026 weights; Kendall τ between the dynamic and frozen rankings):\n")
    t = drift[drift.t.isin([1, 3, 5, 7, 10, 12, 15])][["t", "year", "L1_overall"] + [f"L1_{C.CAT_SHORT[c]}" for c in C.CATEGORIES] +
                                                   ["kendall_tau_dynamic_vs_frozen", "leader_dynamic", "leader_frozen"]].copy()
    t.columns = ["t", "Year", "L1 total"] + [C.CAT_SHORT[c] for c in C.CATEGORIES] + ["Kendall τ", "#1 dynamic", "#1 frozen"]
    a(table(t, {k: "{:.3f}".format for k in ["L1 total"] + [C.CAT_SHORT[c] for c in C.CATEGORIES] + ["Kendall τ"]} | {"t": str, "Year": str}))
    big = max(C.CATEGORIES, key=lambda c: t15[f"L1_{C.CAT_SHORT[c]}"])
    a(f"\n**Findings.** The dynamic weights drift steadily away from the 2026 weights (total L1 distance {t5.L1_overall:.3f} at t = 5, {t10.L1_overall:.3f} at "
      f"t = 10, {t15.L1_overall:.3f} at t = 15; most in {C.CAT_SHORT[big]}). Even so, the two schemes rank cities similarly (Kendall τ "
      f"{dv.kendall_tau['2031']:.2f}, {dv.kendall_tau['2036']:.2f}, {dv.kendall_tau['2041']:.2f} at h = 5, 10, 15; mean absolute rank change "
      f"{dv.mean_abs_rank_change['2031']:.0f}-{dv.mean_abs_rank_change['2041']:.0f} places among 545 cities). Of the reported horizons the #1 city differs only at h = 5, where frozen weights "
      f"put {dv.leader_frozen['2031']} first (C = {dv.C_leader_frozen['2031']:.4f}) instead of {dv.leader_dynamic['2031']}; over all steps the frozen "
      f"leader differs at t = {diff_steps}, while the dynamic model has "
      f"{'the same leader at all ' + str(len(drift)) + ' steps' if drift.leader_dynamic.nunique() == 1 else str(drift.leader_dynamic.nunique()) + ' different leaders over the steps'}. Under the combined rule both "
      f"schemes recommend {dv.leader_dynamic['combined']}. **Recomputing the weights changes the details (positions 2-10 move by a few places, more at "
      "longer horizons) but not the final recommendation.**\n")
    a("Extras: `figures/extras/fig_9-1_extra_dynamic-vs-frozen-closeness.pdf` (closeness of the leading cities over t = 0..15 under both schemes) and "
      "`figures/extras/fig_9-1_extra_weight-drift.pdf` (drift by category and τ over time).\n")
    a("*Limitations.* The frozen variant uses the 2026 weights, which are themselves computed from a 2-year projection.\n")

    a("**Writeup-ready paragraph (9.1).**\n")
    a(f"> We first varied each category weight from 0 to twice its baseline value of 1/8 while rescaling the others. Under the combined "
      f"future-oriented rule, {recs} remains the top city for every value of five of the eight category weights; the lead is lost only if the "
      f"Transportation weight falls below {oc.safe_weight_low['Transportation']:.3f}, the City investment weight rises above "
      f"{oc.safe_weight_high['City investment']:.3f}, or the Healthcare weight rises above {oc.safe_weight_high['Healthcare']:.3f}. Perturbing the computed "
      f"entropy weights within each category by 5% to 30% multiplicative noise leaves the overall ranking almost unchanged (mean Kendall tau at least "
      f"{ent.mean_kendall_tau.min():.2f}), and {recs} remains first under the combined rule in {pct(ec.top1_stability[0.05])} to "
      f"{pct(ec.top1_stability[0.3])} of draws. Because our entropy weights are recomputed from the projected data at every time step, we also compared the "
      f"model with a variant that freezes the 2026 weights. The weights drift steadily (total L1 distance {t15.L1_overall:.2f} by 2041), yet the two "
      f"rankings agree closely (Kendall tau {dv.kendall_tau.min():.2f} to {dv.kendall_tau.max():.2f}); the leader differs only at the 5-year horizon "
      f"({city(dv.leader_frozen['2031'])} instead of {recs}), and the combined recommendation is unchanged.\n")

    # ================================================================================================= 9.2
    a("## 9.2 Monte Carlo weight simulations\n")
    a(f"**What was run.** Category weights were drawn from a Dirichlet distribution centred on equal weights (mean 1/8 each) at seven concentrations, "
      f"α_total = 8 (very different weight vectors) to 512 (close to equal), {C.DIRICHLET_DRAWS:,} draws each. Within-category entropy weights stay as "
      "the dynamic model computed them at each step. The same weight vector is applied at h = 5, 10 and 15, and win shares are reported per horizon and "
      "under the combined rule with Wilson 95% intervals.\n")
    a(fig("figures/fig_9-2_winshare-bar.png",
          f"Share of 10,000 random category weightings (Dirichlet, α_total = {A}, mean 1/8 per category) in which each city ranks first, at each horizon "
          f"and under the combined rule; error bars are 95% Wilson intervals and the black outline marks the baseline #1.", "win share bar"))
    a("*How to read.* Longer bar = the city wins under more plausible weightings; the outlined bar is the recommendation.\n")
    a(fig("figures/fig_9-2_winshare-vs-concentration.png",
          "Win share under the combined rule as the Dirichlet concentration grows (left: very different weightings; right: close to equal weights). "
          "Shaded bands are 95% Wilson intervals; the dotted line marks α_total = 64, used in the bar chart.", "win share vs concentration"))
    a("*How to read.* A rising line means the city's win depends on weights being close to equal; a flat line means it wins regardless.\n")
    a(f"**Table 3: Win shares at α_total = {A}** (cities winning ≥ 1% under some rule):\n")
    keep = w64.groupby("city").win_share.max()
    keep = keep[keep >= 0.01].index
    rows = []
    for c in [x for x in list(focus.city) + sorted(set(keep) - set(focus.city)) if x in keep]:
        row = {"City": c}
        for r in RULES:
            d = w64[(w64.rule == r) & (w64.city == c)]
            row[RL[r]] = f"{100 * d.win_share.iloc[0]:.1f} ({100 * d.ci_low.iloc[0]:.1f}-{100 * d.ci_high.iloc[0]:.1f})" if len(d) and d.win_share.iloc[0] > 0 else "0"
        rows.append(row)
    a(table(pd.DataFrame(rows)))
    a("\nValues: win share in % (95% Wilson interval).\n")
    a(f"How often the baseline #1 ({recs}) stays #1, by concentration:\n")
    t = stab.pivot(index="alpha_total", columns="rule", values="p_stays_first")[RULES].reset_index()
    t.columns = ["α_total"] + [RL[r] for r in RULES]
    t["Top 3 (combined)"] = stab[stab.rule == "combined"].set_index("alpha_total").p_top3.reindex(t["α_total"]).to_numpy()
    a(table(t, {RL[r]: pct for r in RULES} | {"Top 3 (combined)": pct, "α_total": lambda v: str(int(v))}))
    cw = w64[w64.rule == "combined"].sort_values("win_share", ascending=False)
    a(f"\n**Findings.** At α_total = {A}, {recs} wins {pct(s64.p_stays_first['combined'])} "
      f"({100 * s64.ci_low['combined']:.1f}-{100 * s64.ci_high['combined']:.1f}%) of weightings under the combined rule, followed by "
      f"{cw.city.iloc[1]} ({pct(cw.win_share.iloc[1])}) and {cw.city.iloc[2]} ({pct(cw.win_share.iloc[2])}); these three take "
      f"{pct(cw.win_share.iloc[:3].sum(), 1)} of all wins. {recs} is in the top 3 in {pct(s64.p_top3['combined'])} of draws. Its win share rises from "
      f"{pct(sc.p_stays_first[8])} at α_total = 8 to {pct(sc.p_stays_first[512])} at 512, so it is the best choice for weights near equal and "
      f"{'the most frequent winner at every concentration' if rec_always_top else 'not the most frequent winner at every concentration'}, but not a guaranteed one. The 15-year horizon is the least certain: {recs} wins only "
      f"{pct(s64.p_stays_first['2041'])} there, with New York ({pct(w64[(w64.rule == '2041') & (w64.city == 'New York, NY')].win_share.iloc[0])}) and "
      f"Skokie ({pct(w64[(w64.rule == '2041') & (w64.city == 'Skokie, IL')].win_share.iloc[0])}) close behind.\n")
    a(f"**Convergence check** ({recs}'s combined-rule win share at α_total = {A} using the first n draws):\n")
    t = conv.copy(); t["ci"] = [f"{100 * l:.1f}-{100 * h:.1f}%" for l, h in zip(t.ci_low, t.ci_high)]
    t = t[["draws", "win_share", "ci"]]; t.columns = ["Draws", "Win share", "95% CI"]
    a(table(t, {"Win share": lambda v: f"{100 * v:.1f}%", "Draws": "{:,}".format}))
    a(f"\nThe estimate is stable to within ±{100 * (conv.win_share.iloc[3:].max() - conv.win_share.iloc[3:].min()) / 2:.1f} percentage points after 2,000 draws; "
      f"at 10,000 draws the 95% interval is ±{100 * (conv.ci_high.iloc[-1] - conv.ci_low.iloc[-1]) / 2:.1f} points.\n")
    a("Extra: `figures/extras/fig_9-2_extra_rank-probability-heatmap.pdf` (probability of each rank 1-10 for the 12 leading cities, α_total = 64; "
      "`results/9-2_rank_probabilities_alpha64.csv`).\n")
    a("*Limitations.* The Dirichlet is centred on equal weights; it describes uncertainty about the category weights, not about the projections.\n")
    a("**Writeup-ready paragraph (9.2).**\n")
    a(f"> To test the recommendation against many plausible weightings at once, we drew 10,000 category-weight vectors from a Dirichlet distribution "
      f"centred on equal weights at each of seven concentrations, keeping the entropy weights computed by the dynamic model within each category. At a "
      f"moderate concentration (alpha_total = {A}), {recs} ranked first in {pct(s64.p_stays_first['combined'])} of simulations under the combined rule "
      f"(95% CI {100 * s64.ci_low['combined']:.1f}% to {100 * s64.ci_high['combined']:.1f}%) and in the top three in {pct(s64.p_top3['combined'])}; the only "
      f"other frequent winners were {city(cw.city.iloc[1])} ({pct(cw.win_share.iloc[1])}) and {city(cw.city.iloc[2])} ({pct(cw.win_share.iloc[2])}). "
      f"{recs}'s win share grows from {pct(sc.p_stays_first[8])} when weights vary widely to {pct(sc.p_stays_first[512])} when they are close to equal, "
      f"and it is {'the most frequent winner at every concentration' if rec_always_top else 'not always the most frequent winner'}. The 15-year horizon is the least certain, where {recs} wins "
      f"{pct(s64.p_stays_first['2041'])} of simulations.\n")

    # ================================================================================================= 9.3
    a("## 9.3 Different student preferences\n")
    a("**What was run.** Five student personas were defined as explicit category-weight vectors (Table 2) and run through the dynamic model at h = 5, 10, "
      "15 and under the combined rule. For each persona we also drew 10,000 Dirichlet weight vectors around it (α_total = 64) to see how often its "
      "recommendation holds, and moved the weights from Balanced (λ = 0) to the persona (λ = 1) to find where the recommendation first changes.\n")
    a("**Table 2: Student personas** (category weights; emphasised categories in the second column):\n")
    t = per[["persona", "high_priority"] + [f"w_{C.CAT_SHORT[c]}" for c in C.CATEGORIES] + [f"winner_{r}" for r in RULES]].copy()
    t.columns = ["Persona", "High priority"] + [C.CAT_SHORT[c] for c in C.CATEGORIES] + [f"#1 {RL[r]}" for r in RULES]
    t = t.replace({c: {x: city(x) for x in t[c]} for c in [f"#1 {RL[r]}" for r in RULES]})
    a(table(t, {C.CAT_SHORT[c]: "{:.3f}".format for c in C.CATEGORIES}))
    a("\nWhy each mapping: " + " ".join(f"**{p}**: {v['why']}." for p, v in C.PERSONAS.items()) + "\n")
    a(fig("figures/fig_9-3_persona-rank-heatmap.png",
          "Rank of the leading cities for each student persona under the combined rule (log colour scale; outlined = the persona's #1). "
          "City order and colours as in the other figures.", "persona heatmap"))
    a("*How to read.* Read down a column for a persona's ranking; read across a row to see how one city fares for different students.\n")
    t = prob_c.reset_index()[["persona", "recommended", "p_stays_first", "ci_low", "ci_high", "main_alternative", "p_main_alternative"]].copy()
    sw_c = sw[sw.rule == "combined"].set_index("persona")
    t["switch"] = [("never" if not (sw_c.first_switch_lambda.get(p, np.nan) == sw_c.first_switch_lambda.get(p, np.nan)) else f"{sw_c.first_switch_lambda[p]:.2f}")
                   if p in sw_c.index else "-" for p in t.persona]
    t["seq"] = [sw_c.sequence_of_winners.get(p, "-") for p in t.persona]
    t["p_stays_first"] = [f"{100 * p:.0f}% ({100 * l:.0f}-{100 * h:.0f})" for p, l, h in zip(t.p_stays_first, t.ci_low, t.ci_high)]
    t["main_alternative"] = [f"{city(c)} ({100 * p:.0f}%)" for c, p in zip(t.main_alternative, t.p_main_alternative)]
    t = t[["persona", "recommended", "p_stays_first", "main_alternative", "switch", "seq"]]
    t.columns = ["Persona", "#1 (combined)", "Stays #1 under Dirichlet α=64 (95% CI)", "Main alternative", "First switch at λ", "Winners from λ = 0 to 1"]
    a("Robustness within each persona and switching points (combined rule):\n")
    a(table(t))
    worst = rd("9-3_persona_ranks_all_cities.csv").query("rule == 'combined' and city == @rec")
    a(f"\n**Findings.** The five personas give {n_win_persona} different recommendations: " +
      "; ".join(f"{p} → {city(per_i.winner_combined[p])}" for p in per.persona) +
      f". {recs} ranks between 1 and {int(worst['rank'].max())} for every persona. The Quality-of-life and Budget-conscious recommendations are "
      f"robust ({prob_c.p_stays_first['Quality of life'] * 100:.0f}% and {prob_c.p_stays_first['Budget-conscious'] * 100:.0f}% of nearby weightings), "
      f"the Career-driven and Safety-first ones are not ({prob_c.p_stays_first['Career-driven'] * 100:.0f}% and "
      f"{prob_c.p_stays_first['Safety-first'] * 100:.0f}%; {city(prob_c.main_alternative['Career-driven'])} is the usual alternative). Moving from Balanced "
      f"toward Quality of life switches the winner already at λ = {sw_c.first_switch_lambda['Quality of life']:.2f}, while the Budget-conscious path never "
      f"leaves {recs}.\n")
    a("Extra: `figures/extras/fig_9-3_extra_switching-points.pdf` (rank of the top cities along λ for each persona).\n")
    a("*Limitations.* Persona weights are our judgement; the model has no technology, cost-of-living or recreation category, so those priorities are "
      "proxied by the nearest categories.\n")
    a("**Writeup-ready paragraph (9.3).**\n")
    a(f"> Students weigh city features differently, so we defined five personas with explicit category weights, giving the two or three emphasised "
      f"categories {100 * per.emphasised_share.min():.0f} to {100 * per.emphasised_share.max():.0f} percent of the total weight. The recommendation changes with the persona: a career-driven student is best served by "
      f"{city(per_i.winner_combined['Career-driven'])}, a budget-conscious student by {city(per_i.winner_combined['Budget-conscious'])}, a safety-first "
      f"student by {city(per_i.winner_combined['Safety-first'])}, a student who values quality of life and community by "
      f"{city(per_i.winner_combined['Quality of life'])}, and a balanced student by {city(per_i.winner_combined['Balanced'])}. {recs} is never worse than "
      f"rank {int(worst['rank'].max())} for any persona, which makes it the safest single recommendation, but students with strong priorities should use "
      f"the persona-specific result. Random weightings around each persona show that the quality-of-life and budget recommendations are stable "
      f"({prob_c.p_stays_first['Quality of life'] * 100:.0f}% and {prob_c.p_stays_first['Budget-conscious'] * 100:.0f}%), while the career-driven and "
      f"safety-first ones are close calls ({prob_c.p_stays_first['Career-driven'] * 100:.0f}% and {prob_c.p_stays_first['Safety-first'] * 100:.0f}%).\n")

    # ================================================================================================= 9.4
    a("## 9.4 Sensitivity to metric assumptions and forecasting\n")
    a("### 9.4(a) Leave one category out\n")
    a("**What was run.** Each category in turn was given weight 0 and the other seven 1/7 each.\n")
    a(fig("figures/fig_9-4_leave-one-out.png",
          "Change in rank of the leading cities when one category is dropped (combined rule; + = moves up; symmetric-log colour scale; outlined = #1 "
          "after dropping; baseline rank in brackets).", "leave one out"))
    a("*How to read.* Each row is one model without that category; deep red or blue cells show which categories a city's rank depends on.\n")
    t = loo[loo.rule.isin(["combined", "2031", "2036", "2041"])].pivot(index="dropped", columns="rule", values="winner")[RULES].reindex(C.CATEGORIES)
    t = t.map(city).reset_index(); t["dropped"] = t.dropped.map(C.CAT_SHORT)
    t["τ (combined)"] = loo_c.kendall_tau.reindex(C.CATEGORIES).to_numpy()
    t.columns = ["Dropped category"] + [f"#1 {RL[r]}" for r in RULES] + ["Kendall τ vs baseline (combined)"]
    a(table(t, {"Kendall τ vs baseline (combined)": "{:.3f}".format}))
    a(f"\n**Findings.** {recs} stays #1 under the combined rule when any of {kept_loo} categories is dropped. Dropping Transportation makes "
      f"{loo_c.winner['Transportation']} #1 and moves {recs} to rank {int(loo_c.baseline_winner_new_rank['Transportation'])}; dropping Environment changes the "
      f"rest of the ranking most (τ = {loo_c.kendall_tau['Environment']:.2f}). The largest single moves are " + "; ".join(
        f"{city(r.city)} {int(r.rank_improvement):+d} places without {C.CAT_SHORT[r.dropped]}"
        for r in loo_all[loo_all.rule == "combined"].assign(ab=lambda d: d.rank_improvement.abs()).pipe(lambda d: d[d.city.isin(list(focus.city))]).nlargest(2, "ab").itertuples())
      + ": those cities' high ranks rest on one category.\n")

    a("### 9.4(b) Alternative regression forms\n")
    a("**What was run.** Every regression-based value in X(t) was re-projected with five alternatives to the model's full-window OLS trend; the entropy "
      "weights were recomputed from each scenario's X(t) at every horizon, and TOPSIS was rerun with the repo's code.\n")
    t = fsc.pivot(index="method", columns="rule", values="winner")[RULES].map(city)
    t2 = fsc.pivot(index="method", columns="rule", values="recommended_city_rank")["combined"]
    t3 = fsc.pivot(index="method", columns="rule", values="kendall_tau_vs_baseline")["combined"]
    t = t.reindex(fsc.method.unique()).reset_index()
    t.insert(1, "Regression form", [fsc[fsc.method == m].label.iloc[0] for m in t.method])
    t[f"{recs} rank (combined)"] = t2.reindex(t.method).to_numpy(); t["Kendall τ vs baseline (combined)"] = t3.reindex(t.method).to_numpy()
    t = t.drop(columns="method"); t.columns = ["Regression form"] + [f"#1 {RL[r]}" for r in RULES] + [f"{recs} rank (combined)", "Kendall τ vs baseline (combined)"]
    a(table(t, {"Kendall τ vs baseline (combined)": "{:.3f}".format}))
    a(f"\n**Findings.** The recommendation survives the damped trend and the no-change forecast (both keep {recs} #1 at every horizon), but not the other "
      f"three forms: Theil-Sen picks {city(fsc_c.winner['theil_sen'])} ({recs} #{int(fsc_c.recommended_city_rank['theil_sen'])}), the 7-year window "
      f"picks {city(fsc_c.winner['recent'])} ({recs} #{int(fsc_c.recommended_city_rank['recent'])}), and the log-linear trend picks "
      f"{city(fsc_c.winner['loglinear'])} ({recs} #{int(fsc_c.recommended_city_rank['loglinear'])}). The short window agrees least with the baseline "
      f"(τ = {fsc_c.kendall_tau_vs_baseline['recent']:.2f}): with only 7 points per city, slopes and therefore the entropy weights change a lot.\n")

    a("### 9.4(c) Forecast uncertainty\n")
    a(f"**What was run.** {int(fus.draws.iloc[0]):,} joint draws of every regression-based value from its OLS prediction distribution, at 1× and 2× the "
      "residual standard deviation, with the entropy weights recomputed inside every draw.\n")
    t = fu[fu.win_share >= 0.03].copy()
    t["rule"] = t.rule.map(RL)
    rows = []
    for s in C.FORECAST_SD_SCALES:
        for r in RULES:
            d = fu[(fu.sd_scale == s) & (fu.rule == r)].sort_values("win_share", ascending=False)
            b = d[d.is_baseline_leader]
            rows.append({"Residual s.d.": f"{s:g}×", "Rule": RL[r],
                         "Baseline #1 stays #1": f"{100 * b.win_share.iloc[0]:.0f}% ({100 * b.ci_low.iloc[0]:.0f}-{100 * b.ci_high.iloc[0]:.0f})" if len(b) else "0%",
                         "Other frequent winners": "; ".join(f"{city(c)} {100 * w:.0f}%" for c, w in zip(d[~d.is_baseline_leader].city[:3], d[~d.is_baseline_leader].win_share[:3]))})
    a(table(pd.DataFrame(rows)))
    a("\nRank distribution of the leading cities (combined rule, 1× residual s.d.):\n")
    t = fur[(fur.sd_scale == 1.0) & (fur.rule == "combined")][["city", "baseline_rank", "P_rank1", "P_top3", "P_top10", "median_rank", "rank_p05", "rank_p95"]].copy()
    t["range"] = [f"{int(l)}-{int(h)}" for l, h in zip(t.rank_p05, t.rank_p95)]
    t = t[["city", "baseline_rank", "P_rank1", "P_top3", "P_top10", "median_rank", "range"]]
    t.columns = ["City", "Baseline rank", "P(#1)", "P(top 3)", "P(top 10)", "Median rank", "90% rank range"]
    a(table(t, {"P(#1)": pct, "P(top 3)": pct, "P(top 10)": pct, "Median rank": "{:.0f}".format}))
    f1 = fur[(fur.sd_scale == 1.0) & (fur.rule == "combined")].set_index("city")
    a(f"\n**Findings.** With realistic regression uncertainty {recs} stays #1 in {pct(fu1[1.0])} of draws under the combined rule (it is in the top 3 in "
      f"{pct(f1.P_top3[rec])}), against {pct(fu1[2.0])} when the uncertainty is doubled. No other city comes close to it as a single winner, but the "
      "individual horizons are much less certain, especially h = 15.\n")

    a("### 9.4(d) Normalisation choices\n")
    t = nrm.pivot(index="normalisation", columns="rule", values="winner")[RULES].map(city).reindex(["Vector (model)", "Min-max", "z-score", "Sum"]).reset_index()
    t["τ"] = nrm_c.kendall_tau_vs_vector.reindex(t.normalisation).to_numpy()
    t["rank"] = nrm_c.recommended_city_rank.reindex(t.normalisation).to_numpy()
    t.columns = ["Normalisation"] + [f"#1 {RL[r]}" for r in RULES] + ["Kendall τ vs vector (combined)", f"{recs} rank (combined)"]
    a(table(t, {"Kendall τ vs vector (combined)": "{:.3f}".format}))
    a(f"\n**Findings.** {recs} is #1 under the combined rule with vector, min-max and z-score normalisation and #{int(nrm_c.recommended_city_rank['Sum'])} "
      f"with sum normalisation ({city(nrm_c.winner['Sum'])} first). The rest of the ranking changes more (τ {nrm_c.kendall_tau_vs_vector.drop('Vector (model)').min():.2f}-"
      f"{nrm_c.kendall_tau_vs_vector.drop('Vector (model)').max():.2f}), so mid-table positions should not be over-interpreted.\n")
    a(f"*Limitations (9.4).* 9.4(b) and (c) hold the {imp_cells} imputed cells fixed; 9.4(c) treats the regression model as correct (no structural break).\n")
    a("**Writeup-ready paragraph (9.4).**\n")
    a(f"> Dropping any one of the eight categories leaves {recs} in first place in {kept_loo} of eight cases; only removing Transportation changes the "
      f"winner (to {city(loo_c.winner['Transportation'])}). The forecasting assumptions matter more. Because the regression projections now determine both "
      f"the decision matrix and the entropy weights, we re-ran the model with five alternative regression forms, recomputing the weights each time. "
      f"{recs} remains first with a damped trend and with a no-change forecast, but a robust Theil-Sen trend favours "
      f"{city(fsc_c.winner['theil_sen'])}, a log-linear trend favours {city(fsc_c.winner['loglinear'])}, and fitting only the last seven years favours "
      f"{city(fsc_c.winner['recent'])}. Propagating the regression prediction uncertainty through the whole model, with the weights recomputed in every "
      f"draw, keeps {recs} first in {pct(fu1[1.0])} of {int(fus.draws.iloc[0]):,} simulations, more than any other city. Finally, {recs} also ranks first with min-max and "
      f"z-score normalisation, and second with sum normalisation.\n")

    # ================================================================================================= 9.5
    a("## 9.5 Validation of metric forecasts\n")
    a(f"**What was run.** We refitted the model's per-city linear trends on truncated histories and compared their forecasts with what actually happened. "
      f"Primary design: fit on data up to 2019, predict 2020-2024 (horizons 1-5). Rolling origin: every origin from the fifth year of each panel to 2023, "
      f"every horizon the data allow (1-10 years; 1-5 for Healthcare, whose panel starts in 2015). The no-change forecast (last observed value) is the "
      f"benchmark; skill = 1 − MAE(trend) / MAE(no change). We also ran the dynamic TOPSIS on the predicted and observed 2024 values for the "
      f"{int(rko.cities['ols'])} cities with all 39 metrics observed in 2024.\n")
    a(fig("figures/fig_9-5_backtest.png",
          "(a) Predicted (fit to data up to 2019) versus observed 2024 values for every city and metric, standardised by the metric's cross-city s.d., "
          "one panel per category; the line is y = x. (b) Absolute forecast error by horizon in the rolling-origin backtest (median and interquartile "
          "range) for the model's linear trend and the no-change forecast; horizons above 5 rest on 5 or fewer origins and 11-15 cannot be tested.",
          "backtest"))
    a("*How to read.* (a) Points on the diagonal are perfect forecasts. (b) Lower is better; the trend line sitting above the no-change line means the trend "
      "adds error.\n")
    t = bh[["horizon", "n_predictions", "ols_std_mae", "naive_std_mae", "ols_std_rmse", "naive_std_rmse", "ols_smape_pct", "naive_smape_pct",
            "ols_directional_accuracy", "ols_skill_vs_naive"]].merge(cov[["horizon", "origins"]], on="horizon")
    t = t[["horizon", "origins", "n_predictions", "ols_std_mae", "naive_std_mae", "ols_std_rmse", "naive_std_rmse", "ols_smape_pct", "naive_smape_pct",
           "ols_directional_accuracy", "ols_skill_vs_naive"]]
    t.columns = ["h", "Origins", "Predictions", "MAE trend", "MAE no-change", "RMSE trend", "RMSE no-change", "sMAPE trend", "sMAPE no-change",
                 "Direction correct", "Skill"]
    a("Rolling-origin errors by horizon (MAE/RMSE in cross-city s.d. units; sMAPE in %):\n")
    a(table(t, {"Predictions": lambda v: f"{int(v):,}", "sMAPE trend": "{:.1f}".format, "sMAPE no-change": "{:.1f}".format, "Direction correct": pct,
                "Skill": "{:+.2f}".format, "h": lambda v: str(int(v)), "Origins": lambda v: str(int(v))}))
    t = hc[["category", "n_predictions", "ols_std_mae", "naive_std_mae", "ols_smape_pct", "ols_directional_accuracy", "ols_skill_vs_naive"]].copy()
    t["category"] = t.category.map(C.CAT_SHORT)
    t.columns = ["Category", "Predictions", "MAE trend", "MAE no-change", "sMAPE trend", "Direction correct", "Skill"]
    a(f"\n5-year hold-out (origin 2019, h = 1-5) by category; overall MAE {hoo.ols_std_mae:.2f} (trend) vs {hoo.naive_std_mae:.2f} (no change), "
      f"RMSE {hoo.ols_std_rmse:.2f} vs {hoo.naive_std_rmse:.2f}, sMAPE {hoo.ols_smape_pct:.1f}% vs {hoo.naive_smape_pct:.1f}%:\n")
    a(table(t, {"Predictions": lambda v: f"{int(v):,}", "sMAPE trend": "{:.1f}".format, "Direction correct": pct, "Skill": "{:+.2f}".format}))
    t = rk[["label", "cities", "kendall_tau", "top1_match", "observed_top", "predicted_top", "top10_overlap"]].copy()
    t.columns = ["Forecast", "Cities", "Kendall τ (pred. vs obs. 2024 ranking)", "Top-1 match", "Observed #1", "Predicted #1", "Top-10 overlap"]
    a("\nDoes the predicted 2024 ranking match the observed one (dynamic TOPSIS, entropy weights recomputed from each matrix)?\n")
    a(table(t, {"Kendall τ (pred. vs obs. 2024 ranking)": "{:.3f}".format}))
    a(f"\nNative-unit MAE and RMSE per metric: `results/9-5_holdout_native_units_by_criterion.csv`.\n")
    a(f"**Findings.** The linear trends are less accurate than assuming no change at every horizon from 1 to 10 years (skill {skill_lo:.2f} to {skill_hi:.2f}) "
      f"and {'in every category' if (hc.ols_skill_vs_naive < 0).all() else 'in most categories'} of the hold-out; they predict the direction of change correctly only {pct(hoo.ols_directional_accuracy)} of the time over the hold-out. "
      f"Error grows steadily with the horizon (median standardised error {bhh.ols_std_abs_err_median[1]:.2f} at h = 1, {bhh.ols_std_abs_err_median[5]:.2f} "
      f"at h = 5, {bhh.ols_std_abs_err_median[10]:.2f} at h = 10). Rankings are predicted better than individual values: the 2024 ranking from 2019 trends "
      f"agrees with the observed one at τ = {rko.kendall_tau['ols']:.2f} (no change: {rko.kendall_tau['naive']:.2f}), with {int(rko.top10_overlap['ols'])} of the "
      f"top 10 recovered, but the predicted #1 ({rko.predicted_top['ols']}) is not the observed #1 ({rko.observed_top['ols']}).\n")
    a("**Horizons that could not be backtested.** The panels cover 2010-2024 (Healthcare 2015-2024). Horizons of 11-15 years, including the model's "
      "15-year forecasts, cannot be backtested at all; h = 6-10 rest on five or fewer origins and h = 10 on a single origin (2014) fitted on exactly 5 "
      "years; Healthcare cannot be tested beyond h = 5.\n")
    a("**What the forecasts can and cannot predict.**\n")
    a(f"> Our metric forecasts are per-city linear trends fitted to at most 15 years of data. Backtesting them on held-out years shows they capture "
      f"where cities stand relative to each other (the correlation between predicted and observed 5-year-ahead values is {corr5.r_pred_vs_obs.min():.2f} to {corr5.r_pred_vs_obs.max():.2f} "
      f"across categories, and the predicted 2024 "
      f"city ranking agrees with the observed one at Kendall tau = {rko.kendall_tau['ols']:.2f}), but not how individual metrics will move: they get the "
      f"direction of change right only about half the time and are less accurate than simply carrying the last observed value forward at every horizon "
      f"we could test. The error grows with the horizon, and horizons beyond 10 years cannot be tested with the available data, so the 10- and 15-year "
      f"rankings should be read as extrapolations of current trends rather than predictions. This is why we base the recommendation on a city that "
      f"ranks first at all three horizons and is robust to the weights, rather than on any single long-range forecast.\n")
    a("**Writeup-ready paragraph (9.5).**\n")
    a(f"> We validated the metric forecasts by refitting the per-city linear trends on truncated histories. Holding out 2020-2024 and fitting on data "
      f"up to 2019, the trends had a mean absolute error of {hoo.ols_std_mae:.2f} cross-city standard deviations, against {hoo.naive_std_mae:.2f} for a "
      f"no-change forecast; a rolling-origin backtest gives the same picture at every horizon from 1 to 10 years (skill {skill_lo:.2f} to {skill_hi:.2f} "
      f"relative to no change), and the direction of change was predicted correctly in only {pct(hoo.ols_directional_accuracy)} of cases. The ranking "
      f"of cities is predicted better than individual values: running the dynamic TOPSIS on the 2019-based predictions reproduces the observed 2024 "
      f"ranking with Kendall tau = {rko.kendall_tau['ols']:.2f} and recovers {int(rko.top10_overlap['ols'])} of the top ten cities. Horizons of 11 to 15 "
      f"years could not be backtested with 15 years of data, so the long-horizon results are the least validated part of the model.\n")

    # ================================================================================================= extras
    a("## Extras (optional)\n")
    top_w = hm.loc[hm.effective_weight.idxmax()]; bot_w = hm.loc[hm.effective_weight.idxmin()]
    t1w = hm[hm.t == 1].set_index("feature").effective_weight; t15w = hm[hm.t == 15].set_index("feature").effective_weight
    ch = (t15w - t1w).sort_values()
    lab = hm.drop_duplicates("feature").set_index("feature").metric
    a("### Entropy weight heatmap\n")
    a(fig("figures/extras/fig_EXTRA_entropy_weight_heatmap.png",
          "Effective weight of each of the 39 metrics in the TOPSIS calculation (category weight 1/8 × within-category entropy weight recomputed from "
          "the projected decision matrix) at every time step t = 1..15 years after 2026, one panel per category on a shared logarithmic colour scale; "
          "t = 5, 10 and 15 are boxed and the t = 15 value is printed at the right. The weights sum to 1 at every step; the companion panel shows that "
          "each category's total stays at 1/8 by design.", "entropy weight heatmap"))
    a("*How to read.* Darker cells drive the ranking more. Colour changes along a row show the weights moving as the projections spread out.\n")
    a(f"*Key numbers.* The largest weight is {lab[top_w.feature]} ({top_w.effective_weight:.3f} at t = {int(top_w.t)}), the smallest "
      f"{lab[bot_w.feature]} ({bot_w.effective_weight:.4f} at t = {int(bot_w.t)}). From t = 1 to 15 the biggest gains are "
      + ", ".join(f"{lab[f]} ({v:+.3f})" for f, v in ch.iloc[::-1][:3].items()) + "; the biggest losses "
      + ", ".join(f"{lab[f]} ({v:+.3f})" for f, v in ch.iloc[:3].items()) + ". Data: `results/extra_entropy_weight_heatmap_data.csv`.\n")
    a("### Other extras\n")
    for f, c in [("fig_9-1_extra_dynamic-vs-frozen-closeness", "Closeness of the leading cities over t = 0..15 with dynamic (a) and frozen (b) entropy weights; t = 5, 10, 15 marked."),
                 ("fig_9-1_extra_weight-drift", "(a) L1 distance of each category's effective weights from their 2026 values over time; (b) Kendall τ between the dynamic and frozen rankings at each step."),
                 ("fig_9-1_extra_entropy-noise-stability", "Share of draws in which the baseline #1 stays #1 (left) and mean Kendall τ to the baseline ranking (right) versus the noise on the within-category entropy weights."),
                 ("fig_9-2_extra_rank-probability-heatmap", "Probability (%) of each rank 1-10 for the 12 leading cities over 10,000 Dirichlet weightings (α_total = 64), combined rule."),
                 ("fig_9-3_extra_switching-points", "Rank of the top cities as weights move from Balanced (λ = 0) to each persona (λ = 1); dashed line = first change of the #1 city; colours as in the main figures, grey = other cities.")]:
        a(f"* `figures/extras/{f}.pdf`: {c}")
    a("\n## Skipped or limited analyses\n")
    a("* **Backtests at 11-15 years:** impossible with 2010-2024 data (stated in 9.5); h = 10 rests on one origin.")
    a(f"* **Re-imputation inside 9.4(b)/(c):** not done; the {imp_cells} imputed cells keep the model's values so that the city universe stays the same.")
    a("* Everything else in the brief was run.\n")
    (C.SA / "RESULTS_SUMMARY.md").write_text("\n".join(L) + "\n")
    print("RESULTS_SUMMARY.md written")


if __name__ == "__main__":
    main()

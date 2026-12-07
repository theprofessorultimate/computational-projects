# Section 9: Model Testing and Sensitivity Analysis: Results Summary (Team 19406)

**Entropy weight heatmap (extra figure):** `figures/extras/fig_EXTRA_entropy_weight_heatmap.pdf` (and `.png`); numbers in `results/extra_entropy_weight_heatmap_data.csv`.

Reproduce everything (about 1 minute; add `--fresh` to re-run the submitted model first):

```
cd sensitivity-analysis && python run_all.py
```

Every number below is read from `results/*.csv` by `make_summary.py`; nothing is typed in by hand.

## Executive summary

* **Recommendation.** Under the submitted dynamic TOPSIS, **Cambridge, MA** is #1 at h = 5, 10 and 15 and under the combined future-oriented rule (mean closeness over the three horizons), but by small margins: 0.0156 in closeness over San Francisco, CA under the combined rule.
* **Robust in the sense that matters most.** Across 10,000 random category weightings near equal weights (Dirichlet, α_total = 64), Cambridge wins 60% of the time under the combined rule and is in the top 3 in 85%; no other city wins more than 21%. It stays #1 when any single category except Transportation is dropped, under the damped-trend and no-change forecasts, and under min-max and z-score normalisation.
* **Fragile on two categories.** Cambridge's lead rests mainly on Transportation and City investment. Lowering the Transportation weight from 1/8 to 0.116, or raising City investment above 0.134, hands #1 to another city; dropping Transportation makes Skokie, IL #1.
* **The answer depends on the student.** The five personas produce 4 different #1 cities (Career-driven: Palo Alto, CA; Budget-conscious: Cambridge, MA; Safety-first: Boston, MA; Balanced: Cambridge, MA; Quality of life: Skokie, IL).
* **Dynamic vs frozen entropy weights.** Of the three reported horizons, recomputing the weights at every step changes the #1 city only at h = 5 (San Francisco, CA would lead with frozen 2026 weights; frozen weights favour it at t = 3-9); the combined-rule winner is the same, and the two rankings agree closely (Kendall τ 0.91-0.95).
* **The biggest weakness is the forecasts, not the weights.** In backtests the linear trends are less accurate than simply assuming no change at every testable horizon (skill -0.80 to -0.40), get the direction of change right only 51% of the time, and horizons of 11-15 years cannot be tested at all. Alternative regression forms change the #1 city in 3 of 5 alternatives, and propagating regression uncertainty leaves Cambridge #1 in only 55% of draws (at 1× the residual s.d.).

## What the model does

For each of the 39 metrics, a per-city linear regression on the city's own 2010-2024 history (2015-2024 for Healthcare) projects the value at every time step t = 1, ..., 15 years after 2026, clipped to the metric's valid range. At each step the projected values form a decision matrix X(t) of 545 cities × 39 metrics, and the entropy weights are recomputed from scratch from X(t) alone: metrics on which the cities differ more get more weight within their category, and each of the eight categories gets 1/8. TOPSIS then scores each city by its relative closeness to the best and farthest from the worst projected values, giving rankings at t = 5, 10 and 15. Because the weights are recomputed from the projections, they are an output of the model that moves over time, not a fixed input.

## Figure and table priority (cut from the bottom)

Main figures, in priority order:

1. `figures/fig_9-2_winshare-bar.pdf`: 9.2 win share per city with 95% CIs
2. `figures/fig_9-2_winshare-vs-concentration.pdf`: 9.2 win share vs Dirichlet concentration
3. `figures/fig_9-1_tornado.pdf`: 9.1(a) one-at-a-time category sweep
4. `figures/fig_9-3_persona-rank-heatmap.pdf`: 9.3 persona rank heatmap
5. `figures/fig_9-4_leave-one-out.pdf`: 9.4(a) leave-one-category-out
6. `figures/fig_9-5_backtest.pdf`: 9.5 forecast backtest
7. `figures/fig_9-1_dynamic-vs-frozen-rank.pdf`: 9.1(c) dynamic vs frozen entropy weights

Main tables, in priority order: **Table 1** robustness scorecard (below), **Table 2** student personas (9.3), **Table 3** win shares at α_total = 64 (9.2).

## Experiment index

| ID | Section | What varies | Range / parameters | Draws | Seed | Outputs (figures/, results/) |
|---|---|---|---|---|---|---|
| E0 | Step 0 | nothing (reproduce the model) | t = 0..15 | - | - | baseline_check.csv, baseline_rankings.csv, focus_cities.csv |
| E1 | 9.1(a) | one category weight; others rescaled | 0 to 2× baseline (81 points) | deterministic | - | fig_9-1_tornado; 9-1a_oat_grid.csv, 9-1a_oat_summary.csv |
| E2 | 9.1(b) | computed within-category entropy weights (lognormal noise, renormalised in category) | σ = 5%, 10%, 20%, 30% | 5,000 per level | SEED+100..103 | extras/fig_9-1_extra_entropy-noise-stability; 9-1b_entropy_perturbation.csv, 9-1b_entropy_perturbation_winners.csv |
| E3 | 9.1(c) | entropy recomputed each step vs frozen at t = 0 (2026) | t = 0..15 | deterministic | - | fig_9-1_dynamic-vs-frozen-rank; extras/fig_9-1_extra_dynamic-vs-frozen-closeness, extras/fig_9-1_extra_weight-drift; 9-1c_dynamic_vs_frozen_all_cities.csv, 9-1c_dynamic_vs_frozen_summary.csv, 9-1c_closeness_trajectories.csv, 9-1c_weight_drift.csv |
| E4 | 9.2 | category weights ~ Dirichlet(α_total/8 · 1) | α_total = 8, 16, 32, 64, 128, 256, 512 | 10,000 per α | SEED+200..206 | fig_9-2_winshare-bar, fig_9-2_winshare-vs-concentration; extras/fig_9-2_extra_rank-probability-heatmap; 9-2_win_shares.csv, 9-2_baseline_leader_stability.csv, 9-2_rank_probabilities_alpha64.csv, 9-2_convergence.csv |
| E5 | 9.3 | persona category weights | 5 personas | deterministic | - | fig_9-3_persona-rank-heatmap; 9-3_personas.csv, 9-3_persona_ranks_all_cities.csv, 9-3_persona_rank_heatmap_data.csv |
| E6 | 9.3 | Dirichlet around each persona | α_total = 64 | 10,000 per persona | SEED+300..304 | 9-3_persona_robustness.csv |
| E7 | 9.3 | λ from Balanced (0) to persona (1) | 101 points | deterministic | - | extras/fig_9-3_extra_switching-points; 9-3_switching_points.csv, 9-3_switching_paths.csv |
| E8 | 9.4(a) | drop one category (others 1/7) | 8 categories | deterministic | - | fig_9-4_leave-one-out; 9-4a_leave_one_out_summary.csv, 9-4a_leave_one_out_all_cities.csv |
| E9 | 9.4(b) | regression form for every regression cell; entropy recomputed | 6 forms | deterministic | - | 9-4b_forecast_scenarios.csv, 9-4b_forecast_scenarios_focus_ranks.csv |
| E10 | 9.4(c) | regression prediction-interval draws; entropy recomputed in every draw | residual s.d. × 1.0, 2.0 | 2,000 per scale | SEED+401, 402 | 9-4c_forecast_uncertainty_win_shares.csv, 9-4c_forecast_uncertainty_rank_probabilities.csv, 9-4c_setup.csv |
| E11 | 9.4(d) | TOPSIS normalisation | vector, min-max, z-score, sum | deterministic | - | 9-4d_normalisation.csv |
| E12 | 9.5 | forecast origin and horizon | hold-out origin 2019; rolling origins to 2023; h = 1-10 | - | - | fig_9-5_backtest; 9-5_*.csv (7 files) |
| X1 | Extra | nothing (model output) | t = 1..15 | - | - | extras/fig_EXTRA_entropy_weight_heatmap; extra_entropy_weight_heatmap_data.csv |

SEED = 20261116. Figures are in `figures/` (main) and `figures/extras/`, each as PDF (fonts embedded) and 300-dpi PNG.

## File map

* **Main figures (`figures/`):** `fig_9-2_winshare-bar`, `fig_9-2_winshare-vs-concentration`, `fig_9-1_tornado`, `fig_9-3_persona-rank-heatmap`, `fig_9-4_leave-one-out`, `fig_9-5_backtest`, `fig_9-1_dynamic-vs-frozen-rank`.
* **Extras (`figures/extras/`):** `fig_EXTRA_entropy_weight_heatmap` (entropy weight heatmap), `fig_9-1_extra_dynamic-vs-frozen-closeness`, `fig_9-1_extra_weight-drift`, `fig_9-1_extra_entropy-noise-stability`, `fig_9-2_extra_rank-probability-heatmap`, `fig_9-3_extra_switching-points`.
* **Tables (`results/`):** one CSV per table and figure (Experiment index).
* **Code:** `sa/config.py` (all parameters, personas, colours, style), `sa/model.py` (imports and runs the model; fast exact engine), `sa/series.py` (regression forms), `s9_0_baseline.py` to `s9_5_backtest.py`, `s9_extra_weights_heatmap.py`, `make_summary.py`, `run_all.py`.

## Setup and assumptions

* **Model used.** `consolidated/dynamic_topsis/run.run(write=False)` is imported and run once; its X(t), entropy weights and scores for t = 0..15 are cached. Nothing in the model is re-implemented for the main results. The simulations use an exact matrix form of the same TOPSIS (vector normalisation makes R(t) independent of the weights, so D±² = (R − r±)² · w²); it is asserted equal to the repo's `topsis()` (Step 0).
* **Universe.** The model's 545 ranked cities, 39 metrics, 8 categories: Economic, Healthcare, Education, Personal Safety and Community Stability, Environment, Youth, Transportation, City investment.
* **Time steps.** t = 0 is 2026 (the model's base year); h = 5, 10, 15 are 2031, 2036, 2041.
* **Combined future-oriented rule (assumption).** The repo reports a ranking per horizon but no single combined rule, so the combined decision is the mean TOPSIS closeness over h = 5, 10 and 15 (equal weight on each horizon). Every analysis also reports h = 5, 10 and 15 separately.
* **Weight hierarchy.** Effective weight = category weight × within-category entropy weight w_{j|k}(t). Category weights are the model's 1/8 unless an experiment varies them; every perturbed vector is renormalised to sum to 1.
* **What stays fixed when category weights vary (9.1a, 9.2, 9.3, 9.4a).** X(t) and the within-category entropy weights the model computed at each step. They do not depend on the category weights, so this is exact, not an approximation.
* **9.1(b) noise.** w_{j|k} × exp(σz − σ²/2), z ~ N(0,1) independently per metric, step and draw, then renormalised within the category; σ = 0.05, 0.1, 0.2, 0.3.
* **9.1(c) frozen variant.** Within-category entropy weights computed once at t = 0 (2026) and held fixed while X(t) evolves; everything else identical. Its winners and Spearman ρ were checked against the repo's own 'static 2026 weights' sensitivity scenario (asserted equal).
* **9.2 Dirichlet.** α_k = α_total / 8 (mean 1/8 each); α_total = 8, 16, 32, 64, 128, 256, 512; one weight vector per draw is used at all three horizons. Main figure at α_total = 64 (each category weight has s.d. ≈ 0.041 around 0.125). 95% intervals: Wilson score.
* **9.3 personas.** The repo has no technology, cost-of-living, recreation or public-services category, so each persona maps its priorities onto the nearest real categories (rationale in Table 2). Emphasised categories carry 55-60% of the weight; the smallest weight is 0.070 (rule: ≥ 0.03).
* **9.4(b) regression forms.** Re-projected: every (city, metric) cell that has a regression equation in the model (20,949 cells); the 306 cells the model fills by imputation keep their values (re-imputing would change the city universe). The OLS form regenerates the model's X(t) to within 1e-6 and its closeness to within 1e-9 (asserted).
* **9.4(c) forecast uncertainty.** y*(t) = ŷ(t) + s[e_a/√n + e_b (t − t̄)/√Sxx] + s·e_t with e ~ N(0,1); parameter errors shared across years (a coherent trajectory), e_t independent per year, clipped to the valid range; entropy weights recomputed inside every draw. Imputation uncertainty is not included (the repo's own Monte Carlo covers it).
* **9.5 backtests.** The model's training panels; forecasts need ≥ 5 training observations (the model's own minimum). Errors are divided by the metric's cross-city s.d. in the origin year so they can be pooled across metrics.
* **Focus cities and colours.** The top 5 under the combined rule, each horizon's #1 and each persona's #1, ordered by combined baseline rank, with one fixed Okabe-Ito colour each: Cambridge, MA (#0072B2), San Francisco, CA (#D55E00), New York, NY (#009E73), Somerville, MA (#CC79A7), Palo Alto, CA (#E69F00), Skokie, IL (#56B4E9), Boston, MA (#000000). Other cities are grey.

## Baseline reproduction check

All 25 checks passed (`results/baseline_check.csv`): the ranked universe, closeness and rank in 2026, 2031, 2036 and 2041 equal `consolidated/results/rankings_<year>.csv`; the weights equal `weights_by_year.csv`; at every step t = 0..15 the weights are exactly the entropy weights of X(t) and sum to 1; and the fast engine equals the repo's `topsis()` to within 1e-12.

| Rule | #1 | C | #2 | C #2 | #3 | Margin #1-#2 |
|---|---|---|---|---|---|---|
| h = 5 | Cambridge, MA | 0.4970 | San Francisco, CA | 0.4937 | Palo Alto, CA | 0.0033 |
| h = 10 | Cambridge, MA | 0.4869 | San Francisco, CA | 0.4718 | Somerville, MA | 0.0152 |
| h = 15 | Cambridge, MA | 0.4531 | New York, NY | 0.4425 | Mount Vernon, NY | 0.0106 |
| Combined | Cambridge, MA | 0.4790 | San Francisco, CA | 0.4634 | New York, NY | 0.0156 |

## Table 1: Robustness scorecard (main table)

Does Cambridge, the baseline #1 under the combined rule, stay #1?

| Section | Perturbation | Cambridge stays #1 | Note |
|---|---|---|---|
| 9.1(a) | One category weight 0 to 2× | in 5 of 8 categories over the whole range | loses #1 if Healthcare > 0.206, Transportation < 0.116, City investment > 0.134 |
| 9.1(b) | Entropy-weight noise 5% / 10% / 20% / 30% | 100% / 97% / 81% / 70% of draws |  |
| 9.1(c) | Frozen 2026 entropy weights | yes | h = 5 winner becomes San Francisco |
| 9.2 | Dirichlet α_total = 8 / 64 / 512 | 38% / 60% / 74% of draws | top 3 in 85% at α = 64 |
| 9.3 | Five personas | 2 of 5 personas | rank ≤ 4 for every persona |
| 9.4(a) | Drop one category | 7 of 8 | drop Transportation: Skokie |
| 9.4(b) | Alternative regression forms | 2 of 5 | recent: Union City; theil_sen: San Francisco; loglinear: Chandler |
| 9.4(c) | Regression uncertainty 1× / 2× s.d. | 55% / 25% of draws |  |
| 9.4(d) | Min-max / z-score / sum normalisation | yes / yes / no | sum: New York |

*Caption.* Robustness of the recommended city (Cambridge, MA) under the combined future-oriented rule. Across personas its worst rank is 4.

## 9.1 Sensitivity to future factor weights

### 9.1(a) One-at-a-time category sweep

**What was run.** Each of the eight category weights was moved from 0 to twice its baseline value (0 to 0.25, 81 points) while the other seven shared the remainder equally. X(t) and the within-category entropy weights stay as the model computed them. For each point we recorded the leader, the baseline leader's rank and closeness, and its margin over the best rival, at h = 5, 10, 15 and under the combined rule.

![tornado](figures/fig_9-1_tornado.png)

*Caption.* One-at-a-time sensitivity of the #1 city to each category weight. Bars show the closeness margin of the baseline #1 (Cambridge) over the best rival when the category weight is lowered to 0 (light) or raised to 0.25 (dark), with the other categories rescaled; the black line is the baseline margin and the dashed line marks a margin of 0, where the #1 city changes.

*How to read.* A bar crossing the dashed line means that change in one weight alone unseats the #1 city.

Range of each category weight (baseline 0.125) over which the combined-rule #1 is unchanged:

| Category | #1 kept for weight ≥ | #1 kept for weight ≤ | Worst rank of #1 | Who takes over |
|---|---|---|---|---|
| Economic | 0.000 | 0.250 | 1 |  |
| Healthcare | 0.000 | 0.206 | 2 | San Francisco, CA |
| Education | 0.000 | 0.250 | 1 |  |
| Safety & stability | 0.000 | 0.250 | 1 |  |
| Environment | 0.000 | 0.250 | 1 |  |
| Youth | 0.000 | 0.250 | 1 |  |
| Transportation | 0.116 | 0.250 | 10 | Skokie, IL; San Francisco, CA |
| City investment | 0.000 | 0.134 | 9 | San Francisco, CA; Skokie, IL |

**Findings.** The #1 city changes within the 0-2× range for 6, 3 and 2 of the 8 categories at h = 5, 10 and 15, and 3 under the combined rule. Under the combined rule only Transportation, City investment and Healthcare matter: the lead is lost if Transportation falls below 0.116 (a cut of 7.5%), if City investment rises above 0.134, or if Healthcare rises above 0.206. The other five categories can be set anywhere from 0 to 0.25 without changing the winner.

*Limitations.* One weight at a time; joint changes are covered by 9.2.

### 9.1(b) Perturbing the computed entropy weights

**What was run.** At each step the model's computed within-category entropy weights were multiplied by lognormal noise (mean 1, σ = 5-30%), renormalised inside each category (category weights stay 1/8), 5,000 draws per level, independently at each horizon.

| Noise | Rule | Top-1 stable | Top-3 set stable | Mean Kendall τ | Mean Spearman ρ | 95th pct. rank of #1 |
|---|---|---|---|---|---|---|
| 5% | h = 5 | 71% | 61% | 0.985 | 0.9996 | 2 |
| 5% | h = 10 | 99% | 62% | 0.986 | 0.9996 | 1 |
| 5% | h = 15 | 78% | 50% | 0.987 | 0.9996 | 3 |
| 5% | Combined | 100% | 50% | 0.992 | 0.9998 | 1 |
| 10% | h = 5 | 62% | 51% | 0.970 | 0.9985 | 2 |
| 10% | h = 10 | 85% | 53% | 0.971 | 0.9985 | 3 |
| 10% | h = 15 | 66% | 47% | 0.973 | 0.9987 | 3 |
| 10% | Combined | 97% | 50% | 0.983 | 0.9995 | 1 |
| 20% | h = 5 | 53% | 34% | 0.939 | 0.9940 | 3 |
| 20% | h = 10 | 65% | 35% | 0.942 | 0.9944 | 5 |
| 20% | h = 15 | 55% | 28% | 0.945 | 0.9949 | 6 |
| 20% | Combined | 81% | 46% | 0.966 | 0.9980 | 3 |
| 30% | h = 5 | 46% | 21% | 0.908 | 0.9864 | 5 |
| 30% | h = 10 | 53% | 20% | 0.911 | 0.9872 | 6 |
| 30% | h = 15 | 44% | 18% | 0.916 | 0.9884 | 7 |
| 30% | Combined | 70% | 38% | 0.948 | 0.9956 | 3 |

**Findings.** The full rankings barely move (mean Kendall τ ≥ 0.91 even at 30% noise), but the #1 spot at a single horizon is less secure: at 5% noise the h = 5 winner holds in 71% of draws and the h = 15 winner in 78%. Averaging the horizons helps: under the combined rule Cambridge stays #1 in 100%, 97%, 81% and 70% of draws at 5, 10, 20 and 30% noise. The top-3 set is unstable (#2 and #3 swap often).

Figure (extra): `figures/extras/fig_9-1_extra_entropy-noise-stability.pdf`.

*Limitations.* Noise is independent across metrics; real errors in the projections would move the weights in correlated ways (that case is 9.4c).

### 9.1(c) Dynamic vs frozen entropy weights

**What was run.** (i) The submitted dynamic model: entropy weights recomputed from X(t) at every step. (ii) A frozen variant: weights computed once at t = 0 (2026) and held fixed while the projected metrics evolve. Same X(t), same TOPSIS, same 1/8 category weights.

![dynamic vs frozen](figures/fig_9-1_dynamic-vs-frozen-rank.png)

*Caption.* Rank of the leading cities under dynamic (filled) and frozen (open) entropy weights at h = 5, 10, 15 and under the combined rule (log scale; 1 = best). Same cities, order and colours as in every other figure.

*How to read.* A long connector means that city's rank depends on whether the weights are recomputed.

| Rule | #1 dynamic | C (dynamic) | #1 frozen | C (frozen) | #1 changes | Kendall τ | Mean |Δrank| | Max |Δrank| | Top-10 overlap |
|---|---|---|---|---|---|---|---|---|---|
| h = 5 | Cambridge, MA | 0.4970 | San Francisco, CA | 0.5011 | yes | 0.949 | 10.0 | 54 | 10 |
| h = 10 | Cambridge, MA | 0.4869 | Cambridge, MA | 0.4890 | no | 0.916 | 16.3 | 92 | 10 |
| h = 15 | Cambridge, MA | 0.4531 | Cambridge, MA | 0.4660 | no | 0.906 | 18.1 | 101 | 9 |
| Combined | Cambridge, MA | 0.4790 | Cambridge, MA | 0.4834 | no | 0.925 | 14.8 | 85 | 9 |

Ranks of the leading cities (full table for all 545 cities: `results/9-1c_dynamic_vs_frozen_all_cities.csv`):

| City | h = 5 dyn / frozen | h = 10 dyn / frozen | h = 15 dyn / frozen | Combined dyn / frozen |
|---|---|---|---|---|
| Cambridge, MA | 1 / 2 | 1 / 1 | 1 / 1 | 1 / 1 |
| San Francisco, CA | 2 / 1 | 2 / 2 | 5 / 2 | 2 / 2 |
| New York, NY | 5 / 6 | 4 / 5 | 2 / 5 | 3 / 5 |
| Somerville, MA | 4 / 5 | 3 / 4 | 4 / 3 | 4 / 4 |
| Palo Alto, CA | 3 / 3 | 5 / 6 | 11 / 7 | 5 / 6 |
| Skokie, IL | 7 / 4 | 6 / 3 | 6 / 4 | 6 / 3 |
| Boston, MA | 8 / 8 | 7 / 7 | 10 / 8 | 7 / 8 |

Weight drift and agreement over time (L1 distance of the effective weights from the 2026 weights; Kendall τ between the dynamic and frozen rankings):

| t | Year | L1 total | Economic | Healthcare | Education | Safety & stability | Environment | Youth | Transportation | City investment | Kendall τ | #1 dynamic | #1 frozen |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 2027 | 0.022 | 0.001 | 0.002 | 0.004 | 0.003 | 0.004 | 0.002 | 0.003 | 0.002 | 0.988 | Cambridge, MA | Cambridge, MA |
| 3 | 2029 | 0.052 | 0.004 | 0.004 | 0.013 | 0.009 | 0.010 | 0.002 | 0.003 | 0.006 | 0.966 | Cambridge, MA | San Francisco, CA |
| 5 | 2031 | 0.078 | 0.007 | 0.005 | 0.019 | 0.014 | 0.016 | 0.005 | 0.003 | 0.010 | 0.949 | Cambridge, MA | San Francisco, CA |
| 7 | 2033 | 0.100 | 0.006 | 0.008 | 0.024 | 0.018 | 0.020 | 0.008 | 0.003 | 0.013 | 0.933 | Cambridge, MA | San Francisco, CA |
| 10 | 2036 | 0.126 | 0.006 | 0.011 | 0.030 | 0.022 | 0.026 | 0.010 | 0.003 | 0.017 | 0.916 | Cambridge, MA | Cambridge, MA |
| 12 | 2038 | 0.138 | 0.007 | 0.012 | 0.032 | 0.023 | 0.029 | 0.012 | 0.004 | 0.019 | 0.910 | Cambridge, MA | Cambridge, MA |
| 15 | 2041 | 0.161 | 0.009 | 0.013 | 0.034 | 0.024 | 0.032 | 0.023 | 0.006 | 0.021 | 0.906 | Cambridge, MA | Cambridge, MA |

**Findings.** The dynamic weights drift steadily away from the 2026 weights (total L1 distance 0.078 at t = 5, 0.126 at t = 10, 0.161 at t = 15; most in Education). Even so, the two schemes rank cities similarly (Kendall τ 0.95, 0.92, 0.91 at h = 5, 10, 15; mean absolute rank change 10-18 places among 545 cities). Of the reported horizons the #1 city differs only at h = 5, where frozen weights put San Francisco, CA first (C = 0.5011) instead of Cambridge, MA; over all steps the frozen leader differs at t = 3-9, while the dynamic model has the same leader at all 16 steps. Under the combined rule both schemes recommend Cambridge, MA. **Recomputing the weights changes the details (positions 2-10 move by a few places, more at longer horizons) but not the final recommendation.**

Extras: `figures/extras/fig_9-1_extra_dynamic-vs-frozen-closeness.pdf` (closeness of the leading cities over t = 0..15 under both schemes) and `figures/extras/fig_9-1_extra_weight-drift.pdf` (drift by category and τ over time).

*Limitations.* The frozen variant uses the 2026 weights, which are themselves computed from a 2-year projection.

**Writeup-ready paragraph (9.1).**

> We first varied each category weight from 0 to twice its baseline value of 1/8 while rescaling the others. Under the combined future-oriented rule, Cambridge remains the top city for every value of five of the eight category weights; the lead is lost only if the Transportation weight falls below 0.116, the City investment weight rises above 0.134, or the Healthcare weight rises above 0.206. Perturbing the computed entropy weights within each category by 5% to 30% multiplicative noise leaves the overall ranking almost unchanged (mean Kendall tau at least 0.91), and Cambridge remains first under the combined rule in 100% to 70% of draws. Because our entropy weights are recomputed from the projected data at every time step, we also compared the model with a variant that freezes the 2026 weights. The weights drift steadily (total L1 distance 0.16 by 2041), yet the two rankings agree closely (Kendall tau 0.91 to 0.95); the leader differs only at the 5-year horizon (San Francisco instead of Cambridge), and the combined recommendation is unchanged.

## 9.2 Monte Carlo weight simulations

**What was run.** Category weights were drawn from a Dirichlet distribution centred on equal weights (mean 1/8 each) at seven concentrations, α_total = 8 (very different weight vectors) to 512 (close to equal), 10,000 draws each. Within-category entropy weights stay as the dynamic model computed them at each step. The same weight vector is applied at h = 5, 10 and 15, and win shares are reported per horizon and under the combined rule with Wilson 95% intervals.

![win share bar](figures/fig_9-2_winshare-bar.png)

*Caption.* Share of 10,000 random category weightings (Dirichlet, α_total = 64, mean 1/8 per category) in which each city ranks first, at each horizon and under the combined rule; error bars are 95% Wilson intervals and the black outline marks the baseline #1.

*How to read.* Longer bar = the city wins under more plausible weightings; the outlined bar is the recommendation.

![win share vs concentration](figures/fig_9-2_winshare-vs-concentration.png)

*Caption.* Win share under the combined rule as the Dirichlet concentration grows (left: very different weightings; right: close to equal weights). Shaded bands are 95% Wilson intervals; the dotted line marks α_total = 64, used in the bar chart.

*How to read.* A rising line means the city's win depends on weights being close to equal; a flat line means it wins regardless.

**Table 3: Win shares at α_total = 64** (cities winning ≥ 1% under some rule):

| City | h = 5 | h = 10 | h = 15 | Combined |
|---|---|---|---|---|
| Cambridge, MA | 52.9 (51.9-53.9) | 59.5 (58.6-60.5) | 38.8 (37.9-39.8) | 59.6 (58.6-60.5) |
| San Francisco, CA | 30.7 (29.8-31.6) | 22.7 (21.9-23.5) | 10.4 (9.9-11.1) | 21.3 (20.6-22.2) |
| New York, NY | 0 | 0 | 25.2 (24.3-26.1) | 0.1 (0.1-0.2) |
| Skokie, IL | 16.2 (15.5-16.9) | 17.6 (16.9-18.3) | 22.7 (21.9-23.6) | 18.7 (18.0-19.5) |
| Mount Vernon, NY | 0 | 0 | 2.3 (2.0-2.6) | 0 |

Values: win share in % (95% Wilson interval).

How often the baseline #1 (Cambridge) stays #1, by concentration:

| α_total | h = 5 | h = 10 | h = 15 | Combined | Top 3 (combined) |
|---|---|---|---|---|---|
| 8 | 45% | 44% | 16% | 38% | 60% |
| 16 | 50% | 52% | 24% | 48% | 68% |
| 32 | 52% | 57% | 31% | 56% | 77% |
| 64 | 53% | 60% | 39% | 60% | 85% |
| 128 | 53% | 62% | 48% | 62% | 92% |
| 256 | 55% | 67% | 62% | 68% | 98% |
| 512 | 55% | 73% | 77% | 74% | 100% |

**Findings.** At α_total = 64, Cambridge wins 60% (58.6-60.5%) of weightings under the combined rule, followed by San Francisco, CA (21%) and Skokie, IL (19%); these three take 99.6% of all wins. Cambridge is in the top 3 in 85% of draws. Its win share rises from 38% at α_total = 8 to 74% at 512, so it is the best choice for weights near equal and the most frequent winner at every concentration, but not a guaranteed one. The 15-year horizon is the least certain: Cambridge wins only 39% there, with New York (25%) and Skokie (23%) close behind.

**Convergence check** (Cambridge's combined-rule win share at α_total = 64 using the first n draws):

| Draws | Win share | 95% CI |
|---|---|---|
| 250 | 62.0% | 55.8-67.8% |
| 500 | 60.8% | 56.5-65.0% |
| 1,000 | 59.4% | 56.3-62.4% |
| 2,000 | 61.3% | 59.1-63.4% |
| 4,000 | 60.2% | 58.6-61.7% |
| 6,000 | 59.5% | 58.2-60.7% |
| 8,000 | 59.5% | 58.4-60.6% |
| 10,000 | 59.6% | 58.6-60.5% |

The estimate is stable to within ±0.9 percentage points after 2,000 draws; at 10,000 draws the 95% interval is ±1.0 points.

Extra: `figures/extras/fig_9-2_extra_rank-probability-heatmap.pdf` (probability of each rank 1-10 for the 12 leading cities, α_total = 64; `results/9-2_rank_probabilities_alpha64.csv`).

*Limitations.* The Dirichlet is centred on equal weights; it describes uncertainty about the category weights, not about the projections.

**Writeup-ready paragraph (9.2).**

> To test the recommendation against many plausible weightings at once, we drew 10,000 category-weight vectors from a Dirichlet distribution centred on equal weights at each of seven concentrations, keeping the entropy weights computed by the dynamic model within each category. At a moderate concentration (alpha_total = 64), Cambridge ranked first in 60% of simulations under the combined rule (95% CI 58.6% to 60.5%) and in the top three in 85%; the only other frequent winners were San Francisco (21%) and Skokie (19%). Cambridge's win share grows from 38% when weights vary widely to 74% when they are close to equal, and it is the most frequent winner at every concentration. The 15-year horizon is the least certain, where Cambridge wins 39% of simulations.

## 9.3 Different student preferences

**What was run.** Five student personas were defined as explicit category-weight vectors (Table 2) and run through the dynamic model at h = 5, 10, 15 and under the combined rule. For each persona we also drew 10,000 Dirichlet weight vectors around it (α_total = 64) to see how often its recommendation holds, and moved the weights from Balanced (λ = 0) to the persona (λ = 1) to find where the recommendation first changes.

**Table 2: Student personas** (category weights; emphasised categories in the second column):

| Persona | High priority | Economic | Healthcare | Education | Safety & stability | Environment | Youth | Transportation | City investment | #1 h = 5 | #1 h = 10 | #1 h = 15 | #1 Combined |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Career-driven | Economic, Education | 0.300 | 0.070 | 0.280 | 0.070 | 0.070 | 0.070 | 0.070 | 0.070 | Palo Alto | Palo Alto | Mountain View | Palo Alto |
| Budget-conscious | Economic, Transportation | 0.300 | 0.075 | 0.075 | 0.075 | 0.075 | 0.075 | 0.250 | 0.075 | Cambridge | Cambridge | New York | Cambridge |
| Safety-first | Safety & stability, Healthcare | 0.075 | 0.250 | 0.075 | 0.300 | 0.075 | 0.075 | 0.075 | 0.075 | San Francisco | Boston | Boston | Boston |
| Balanced | none (equal) | 0.125 | 0.125 | 0.125 | 0.125 | 0.125 | 0.125 | 0.125 | 0.125 | Cambridge | Cambridge | Cambridge | Cambridge |
| Quality of life | Environment, Youth, City investment | 0.080 | 0.080 | 0.080 | 0.080 | 0.200 | 0.200 | 0.080 | 0.200 | Skokie | Skokie | Skokie | Skokie |

Why each mapping: **Career-driven**: economic opportunity and education/talent; the model has no technology category. **Budget-conscious**: affordability (rent burden, home value/income, poverty are Economic metrics) and car-free mobility. **Safety-first**: personal safety, community stability and health/mental-health care access. **Balanced**: baseline: equal 1/8 category weights. **Quality of life**: environment/climate, youth community and public services/recreation (library and parks spending).

![persona heatmap](figures/fig_9-3_persona-rank-heatmap.png)

*Caption.* Rank of the leading cities for each student persona under the combined rule (log colour scale; outlined = the persona's #1). City order and colours as in the other figures.

*How to read.* Read down a column for a persona's ranking; read across a row to see how one city fares for different students.

Robustness within each persona and switching points (combined rule):

| Persona | #1 (combined) | Stays #1 under Dirichlet α=64 (95% CI) | Main alternative | First switch at λ | Winners from λ = 0 to 1 |
|---|---|---|---|---|---|
| Career-driven | Palo Alto, CA | 56% (55-57) | Cambridge (35%) | 0.81 | Cambridge, MA -> Palo Alto, CA |
| Budget-conscious | Cambridge, MA | 94% (93-94) | New York (5%) | never | Cambridge, MA |
| Safety-first | Boston, MA | 46% (45-47) | Cambridge (20%) | 0.65 | Cambridge, MA -> San Francisco, CA -> Boston, MA |
| Balanced | Cambridge, MA | 59% (59-60) | San Francisco (22%) | - | - |
| Quality of life | Skokie, IL | 91% (90-91) | Cambridge (7%) | 0.14 | Cambridge, MA -> San Francisco, CA -> Skokie, IL |

**Findings.** The five personas give 4 different recommendations: Career-driven → Palo Alto; Budget-conscious → Cambridge; Safety-first → Boston; Balanced → Cambridge; Quality of life → Skokie. Cambridge ranks between 1 and 4 for every persona. The Quality-of-life and Budget-conscious recommendations are robust (91% and 94% of nearby weightings), the Career-driven and Safety-first ones are not (56% and 46%; Cambridge is the usual alternative). Moving from Balanced toward Quality of life switches the winner already at λ = 0.14, while the Budget-conscious path never leaves Cambridge.

Extra: `figures/extras/fig_9-3_extra_switching-points.pdf` (rank of the top cities along λ for each persona).

*Limitations.* Persona weights are our judgement; the model has no technology, cost-of-living or recreation category, so those priorities are proxied by the nearest categories.

**Writeup-ready paragraph (9.3).**

> Students weigh city features differently, so we defined five personas with explicit category weights, giving the two or three emphasised categories 55 to 60 percent of the total weight. The recommendation changes with the persona: a career-driven student is best served by Palo Alto, a budget-conscious student by Cambridge, a safety-first student by Boston, a student who values quality of life and community by Skokie, and a balanced student by Cambridge. Cambridge is never worse than rank 4 for any persona, which makes it the safest single recommendation, but students with strong priorities should use the persona-specific result. Random weightings around each persona show that the quality-of-life and budget recommendations are stable (91% and 94%), while the career-driven and safety-first ones are close calls (56% and 46%).

## 9.4 Sensitivity to metric assumptions and forecasting

### 9.4(a) Leave one category out

**What was run.** Each category in turn was given weight 0 and the other seven 1/7 each.

![leave one out](figures/fig_9-4_leave-one-out.png)

*Caption.* Change in rank of the leading cities when one category is dropped (combined rule; + = moves up; symmetric-log colour scale; outlined = #1 after dropping; baseline rank in brackets).

*How to read.* Each row is one model without that category; deep red or blue cells show which categories a city's rank depends on.

| Dropped category | #1 h = 5 | #1 h = 10 | #1 h = 15 | #1 Combined | Kendall τ vs baseline (combined) |
|---|---|---|---|---|---|
| Economic | Cambridge | Cambridge | Cambridge | Cambridge | 0.936 |
| Healthcare | Cambridge | Cambridge | Cambridge | Cambridge | 0.936 |
| Education | San Francisco | Cambridge | Cambridge | Cambridge | 0.891 |
| Safety & stability | Cambridge | Cambridge | Cambridge | Cambridge | 0.922 |
| Environment | San Francisco | Cambridge | Cambridge | Cambridge | 0.610 |
| Youth | Cambridge | Cambridge | Cambridge | Cambridge | 0.955 |
| Transportation | Skokie | Skokie | Skokie | Skokie | 0.833 |
| City investment | Cambridge | Cambridge | New York | Cambridge | 0.822 |

**Findings.** Cambridge stays #1 under the combined rule when any of 7 categories is dropped. Dropping Transportation makes Skokie, IL #1 and moves Cambridge to rank 10; dropping Environment changes the rest of the ranking most (τ = 0.61). The largest single moves are New York -59 places without Transportation; Skokie -47 places without City investment: those cities' high ranks rest on one category.

### 9.4(b) Alternative regression forms

**What was run.** Every regression-based value in X(t) was re-projected with five alternatives to the model's full-window OLS trend; the entropy weights were recomputed from each scenario's X(t) at every horizon, and TOPSIS was rerun with the repo's code.

| Regression form | #1 h = 5 | #1 h = 10 | #1 h = 15 | #1 Combined | Cambridge rank (combined) | Kendall τ vs baseline (combined) |
|---|---|---|---|---|---|---|
| Baseline: OLS trend, full window | Cambridge | Cambridge | Cambridge | Cambridge | 1 | 1.000 |
| OLS trend, last 7 years | New York | Union City | Union City | Union City | 6 | 0.480 |
| Theil-Sen robust trend | San Francisco | San Francisco | San Francisco | San Francisco | 2 | 0.854 |
| Log-linear trend | Chandler | Chandler | Chandler | Chandler | 9 | 0.801 |
| Damped trend (φ = 0.9) | Cambridge | Cambridge | Cambridge | Cambridge | 1 | 0.885 |
| No change (last value) | Cambridge | Cambridge | Cambridge | Cambridge | 1 | 0.721 |

**Findings.** The recommendation survives the damped trend and the no-change forecast (both keep Cambridge #1 at every horizon), but not the other three forms: Theil-Sen picks San Francisco (Cambridge #2), the 7-year window picks Union City (Cambridge #6), and the log-linear trend picks Chandler (Cambridge #9). The short window agrees least with the baseline (τ = 0.48): with only 7 points per city, slopes and therefore the entropy weights change a lot.

### 9.4(c) Forecast uncertainty

**What was run.** 2,000 joint draws of every regression-based value from its OLS prediction distribution, at 1× and 2× the residual standard deviation, with the entropy weights recomputed inside every draw.

| Residual s.d. | Rule | Baseline #1 stays #1 | Other frequent winners |
|---|---|---|---|
| 1× | h = 5 | 48% (46-50) | San Francisco 17%; Skokie 9%; Davis 7% |
| 1× | h = 10 | 44% (42-46) | Somerville 15%; San Francisco 15%; Skokie 9% |
| 1× | h = 15 | 28% (26-30) | Mount Vernon 18%; Somerville 16%; New York 13% |
| 1× | Combined | 55% (53-57) | San Francisco 14%; Somerville 12%; Skokie 7% |
| 2× | h = 5 | 22% (20-24) | Davis 15%; Somerville 10%; Washington 9% |
| 2× | h = 10 | 18% (16-20) | Somerville 14%; San Francisco 11%; Miami Beach 9% |
| 2× | h = 15 | 15% (14-17) | Somerville 15%; Mount Vernon 11%; New York 9% |
| 2× | Combined | 25% (23-27) | Somerville 16%; San Francisco 10%; New York 8% |

Rank distribution of the leading cities (combined rule, 1× residual s.d.):

| City | Baseline rank | P(#1) | P(top 3) | P(top 10) | Median rank | 90% rank range |
|---|---|---|---|---|---|---|
| Cambridge, MA | 1 | 55% | 92% | 100% | 1 | 1-4 |
| San Francisco, CA | 2 | 14% | 53% | 99% | 3 | 1-8 |
| New York, NY | 3 | 7% | 42% | 99% | 4 | 1-8 |
| Somerville, MA | 4 | 12% | 54% | 99% | 3 | 1-8 |
| Palo Alto, CA | 5 | 1% | 9% | 79% | 7 | 3-14 |
| Skokie, IL | 6 | 7% | 18% | 60% | 8 | 1-18 |
| Boston, MA | 7 | 0% | 2% | 83% | 8 | 4-12 |

**Findings.** With realistic regression uncertainty Cambridge stays #1 in 55% of draws under the combined rule (it is in the top 3 in 92%), against 25% when the uncertainty is doubled. No other city comes close to it as a single winner, but the individual horizons are much less certain, especially h = 15.

### 9.4(d) Normalisation choices

| Normalisation | #1 h = 5 | #1 h = 10 | #1 h = 15 | #1 Combined | Kendall τ vs vector (combined) | Cambridge rank (combined) |
|---|---|---|---|---|---|---|
| Vector (model) | Cambridge | Cambridge | Cambridge | Cambridge | 1.000 | 1 |
| Min-max | Cambridge | Cambridge | Newton | Cambridge | 0.746 | 1 |
| z-score | Cambridge | Cambridge | Cambridge | Cambridge | 0.800 | 1 |
| Sum | Cambridge | New York | Mount Vernon | New York | 0.839 | 2 |

**Findings.** Cambridge is #1 under the combined rule with vector, min-max and z-score normalisation and #2 with sum normalisation (New York first). The rest of the ranking changes more (τ 0.75-0.84), so mid-table positions should not be over-interpreted.

*Limitations (9.4).* 9.4(b) and (c) hold the 306 imputed cells fixed; 9.4(c) treats the regression model as correct (no structural break).

**Writeup-ready paragraph (9.4).**

> Dropping any one of the eight categories leaves Cambridge in first place in 7 of eight cases; only removing Transportation changes the winner (to Skokie). The forecasting assumptions matter more. Because the regression projections now determine both the decision matrix and the entropy weights, we re-ran the model with five alternative regression forms, recomputing the weights each time. Cambridge remains first with a damped trend and with a no-change forecast, but a robust Theil-Sen trend favours San Francisco, a log-linear trend favours Chandler, and fitting only the last seven years favours Union City. Propagating the regression prediction uncertainty through the whole model, with the weights recomputed in every draw, keeps Cambridge first in 55% of 2,000 simulations, more than any other city. Finally, Cambridge also ranks first with min-max and z-score normalisation, and second with sum normalisation.

## 9.5 Validation of metric forecasts

**What was run.** We refitted the model's per-city linear trends on truncated histories and compared their forecasts with what actually happened. Primary design: fit on data up to 2019, predict 2020-2024 (horizons 1-5). Rolling origin: every origin from the fifth year of each panel to 2023, every horizon the data allow (1-10 years; 1-5 for Healthcare, whose panel starts in 2015). The no-change forecast (last observed value) is the benchmark; skill = 1 − MAE(trend) / MAE(no change). We also ran the dynamic TOPSIS on the predicted and observed 2024 values for the 288 cities with all 39 metrics observed in 2024.

![backtest](figures/fig_9-5_backtest.png)

*Caption.* (a) Predicted (fit to data up to 2019) versus observed 2024 values for every city and metric, standardised by the metric's cross-city s.d., one panel per category; the line is y = x. (b) Absolute forecast error by horizon in the rolling-origin backtest (median and interquartile range) for the model's linear trend and the no-change forecast; horizons above 5 rest on 5 or fewer origins and 11-15 cannot be tested.

*How to read.* (a) Points on the diagonal are perfect forecasts. (b) Lower is better; the trend line sitting above the no-change line means the trend adds error.

Rolling-origin errors by horizon (MAE/RMSE in cross-city s.d. units; sMAPE in %):

| h | Origins | Predictions | MAE trend | MAE no-change | RMSE trend | RMSE no-change | sMAPE trend | sMAPE no-change | Direction correct | Skill |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 10 | 188,008 | 0.277 | 0.183 | 0.592 | 0.450 | 14.6 | 9.1 | 49% | -0.51 |
| 2 | 9 | 167,483 | 0.368 | 0.263 | 0.747 | 0.533 | 19.7 | 13.1 | 50% | -0.40 |
| 3 | 8 | 146,809 | 0.454 | 0.319 | 0.857 | 0.573 | 25.0 | 16.0 | 50% | -0.42 |
| 4 | 7 | 126,185 | 0.545 | 0.367 | 0.981 | 0.633 | 30.4 | 18.2 | 50% | -0.48 |
| 5 | 6 | 105,707 | 0.624 | 0.399 | 1.049 | 0.630 | 35.6 | 19.9 | 50% | -0.56 |
| 6 | 5 | 84,970 | 0.686 | 0.421 | 1.094 | 0.647 | 40.1 | 21.1 | 49% | -0.63 |
| 7 | 4 | 67,754 | 0.752 | 0.450 | 1.153 | 0.666 | 44.5 | 22.4 | 49% | -0.67 |
| 8 | 3 | 50,790 | 0.828 | 0.489 | 1.249 | 0.711 | 49.3 | 23.9 | 49% | -0.69 |
| 9 | 2 | 33,750 | 0.911 | 0.518 | 1.367 | 0.745 | 54.3 | 25.1 | 49% | -0.76 |
| 10 | 1 | 16,769 | 0.985 | 0.546 | 1.472 | 0.781 | 59.2 | 26.4 | 49% | -0.80 |

5-year hold-out (origin 2019, h = 1-5) by category; overall MAE 0.51 (trend) vs 0.34 (no change), RMSE 0.99 vs 0.66, sMAPE 25.9% vs 15.7%:

| Category | Predictions | MAE trend | MAE no-change | sMAPE trend | Direction correct | Skill |
|---|---|---|---|---|---|---|
| City investment | 12,170 | 0.369 | 0.288 | 33.7 | 50% | -0.28 |
| Economic | 16,350 | 0.968 | 0.529 | 35.7 | 36% | -0.83 |
| Education | 10,759 | 0.410 | 0.332 | 24.5 | 62% | -0.23 |
| Environment | 4,070 | 1.210 | 0.862 | 24.1 | 56% | -0.40 |
| Healthcare | 16,350 | 0.530 | 0.321 | 23.2 | 62% | -0.65 |
| Safety & stability | 15,574 | 0.375 | 0.301 | 20.4 | 51% | -0.24 |
| Transportation | 10,900 | 0.194 | 0.145 | 39.2 | 44% | -0.34 |
| Youth | 16,350 | 0.352 | 0.239 | 10.4 | 49% | -0.47 |

Does the predicted 2024 ranking match the observed one (dynamic TOPSIS, entropy weights recomputed from each matrix)?

| Forecast | Cities | Kendall τ (pred. vs obs. 2024 ranking) | Top-1 match | Observed #1 | Predicted #1 | Top-10 overlap |
|---|---|---|---|---|---|---|
| Baseline: OLS trend, full window | 288 | 0.590 | False | San Francisco, CA | Palo Alto, CA | 8 |
| OLS trend, last 7 years | 288 | 0.629 | False | San Francisco, CA | Palo Alto, CA | 7 |
| Theil-Sen robust trend | 288 | 0.609 | False | San Francisco, CA | Boulder, CO | 7 |
| Log-linear trend | 288 | 0.556 | False | San Francisco, CA | Santa Clarita, CA | 5 |
| Damped trend (φ = 0.9) | 288 | 0.616 | False | San Francisco, CA | Palo Alto, CA | 8 |
| No change (last value) | 288 | 0.711 | False | San Francisco, CA | Berkeley, CA | 8 |

Native-unit MAE and RMSE per metric: `results/9-5_holdout_native_units_by_criterion.csv`.

**Findings.** The linear trends are less accurate than assuming no change at every horizon from 1 to 10 years (skill -0.80 to -0.40) and in every category of the hold-out; they predict the direction of change correctly only 51% of the time over the hold-out. Error grows steadily with the horizon (median standardised error 0.14 at h = 1, 0.36 at h = 5, 0.69 at h = 10). Rankings are predicted better than individual values: the 2024 ranking from 2019 trends agrees with the observed one at τ = 0.59 (no change: 0.71), with 8 of the top 10 recovered, but the predicted #1 (Palo Alto, CA) is not the observed #1 (San Francisco, CA).

**Horizons that could not be backtested.** The panels cover 2010-2024 (Healthcare 2015-2024). Horizons of 11-15 years, including the model's 15-year forecasts, cannot be backtested at all; h = 6-10 rest on five or fewer origins and h = 10 on a single origin (2014) fitted on exactly 5 years; Healthcare cannot be tested beyond h = 5.

**What the forecasts can and cannot predict.**

> Our metric forecasts are per-city linear trends fitted to at most 15 years of data. Backtesting them on held-out years shows they capture where cities stand relative to each other (the correlation between predicted and observed 5-year-ahead values is 0.46 to 0.93 across categories, and the predicted 2024 city ranking agrees with the observed one at Kendall tau = 0.59), but not how individual metrics will move: they get the direction of change right only about half the time and are less accurate than simply carrying the last observed value forward at every horizon we could test. The error grows with the horizon, and horizons beyond 10 years cannot be tested with the available data, so the 10- and 15-year rankings should be read as extrapolations of current trends rather than predictions. This is why we base the recommendation on a city that ranks first at all three horizons and is robust to the weights, rather than on any single long-range forecast.

**Writeup-ready paragraph (9.5).**

> We validated the metric forecasts by refitting the per-city linear trends on truncated histories. Holding out 2020-2024 and fitting on data up to 2019, the trends had a mean absolute error of 0.51 cross-city standard deviations, against 0.34 for a no-change forecast; a rolling-origin backtest gives the same picture at every horizon from 1 to 10 years (skill -0.80 to -0.40 relative to no change), and the direction of change was predicted correctly in only 51% of cases. The ranking of cities is predicted better than individual values: running the dynamic TOPSIS on the 2019-based predictions reproduces the observed 2024 ranking with Kendall tau = 0.59 and recovers 8 of the top ten cities. Horizons of 11 to 15 years could not be backtested with 15 years of data, so the long-horizon results are the least validated part of the model.

## Extras (optional)

### Entropy weight heatmap

![entropy weight heatmap](figures/extras/fig_EXTRA_entropy_weight_heatmap.png)

*Caption.* Effective weight of each of the 39 metrics in the TOPSIS calculation (category weight 1/8 × within-category entropy weight recomputed from the projected decision matrix) at every time step t = 1..15 years after 2026, one panel per category on a shared logarithmic colour scale; t = 5, 10 and 15 are boxed and the t = 15 value is printed at the right. The weights sum to 1 at every step; the companion panel shows that each category's total stays at 1/8 by design.

*How to read.* Darker cells drive the ranking more. Colour changes along a row show the weights moving as the projections spread out.

*Key numbers.* The largest weight is PM2.5, annual mean (0.117 at t = 15), the smallest No-vehicle households % (0.0004 at t = 15). From t = 1 to 15 the biggest gains are Bachelor's or higher % (+0.015), PM2.5, annual mean (+0.014), Transport infra. / cap. (+0.006); the biggest losses PM2.5, 98th pct. 24-h (-0.014), Pupil-teacher ratio (-0.012), Library spending / cap. (-0.008). Data: `results/extra_entropy_weight_heatmap_data.csv`.

### Other extras

* `figures/extras/fig_9-1_extra_dynamic-vs-frozen-closeness.pdf`: Closeness of the leading cities over t = 0..15 with dynamic (a) and frozen (b) entropy weights; t = 5, 10, 15 marked.
* `figures/extras/fig_9-1_extra_weight-drift.pdf`: (a) L1 distance of each category's effective weights from their 2026 values over time; (b) Kendall τ between the dynamic and frozen rankings at each step.
* `figures/extras/fig_9-1_extra_entropy-noise-stability.pdf`: Share of draws in which the baseline #1 stays #1 (left) and mean Kendall τ to the baseline ranking (right) versus the noise on the within-category entropy weights.
* `figures/extras/fig_9-2_extra_rank-probability-heatmap.pdf`: Probability (%) of each rank 1-10 for the 12 leading cities over 10,000 Dirichlet weightings (α_total = 64), combined rule.
* `figures/extras/fig_9-3_extra_switching-points.pdf`: Rank of the top cities as weights move from Balanced (λ = 0) to each persona (λ = 1); dashed line = first change of the #1 city; colours as in the main figures, grey = other cities.

## Skipped or limited analyses

* **Backtests at 11-15 years:** impossible with 2010-2024 data (stated in 9.5); h = 10 rests on one origin.
* **Re-imputation inside 9.4(b)/(c):** not done; the 306 imputed cells keep the model's values so that the city universe stays the same.
* Everything else in the brief was run.


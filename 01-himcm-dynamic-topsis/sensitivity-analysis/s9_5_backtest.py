#!/usr/bin/env python3
"""9.5 Validation of the metric forecasts (backtests).

Data: the model's own training panels (assemble.training_panels; 2010-2024, Healthcare 2015-2024), all 545 ranked
cities and all 39 criteria. The model's forecast is the per-city OLS trend (sa/series `ols`, shown in 9.4b to
reproduce the model's X(t)); alternatives from 9.4b are scored too, above all the no-change forecast.

Primary design: hold out the last 5 years (origin 2019: fit on <= 2019 with >= 5 observations, predict 2020-2024,
horizons 1-5). Rolling origin: every origin from (window start + 4) to 2023 and every horizon up to 2024 - origin
(1-10 years for 2010-2024 panels, 1-5 for Healthcare). Horizons of 11-15 years cannot be backtested with these data,
and h = 10 rests on a single origin (2014) fitted on exactly 5 years.

Errors are compared across criteria after dividing by the criterion's cross-city s.d. in the origin year
("standardised error"); MAE and RMSE are also given in native units per criterion, plus sMAPE and directional
accuracy (sign of predicted vs. observed change from the last observed value).
Ranking test: the dynamic TOPSIS (entropy weights recomputed from each matrix with the repo's weighting.step_weights,
repo topsis()) on predicted vs observed 2024 values for every ranked city with all 39 criteria observed in 2024.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import kendalltau

from sa import config as C
from sa import model as M
from sa import series as S


def predictions(base, H) -> pd.DataFrame:
    U = set(base["universe"])
    out = []
    for f, h in H.items():
        keep = np.isin(h["geo"], list(U))
        Y, t, geo = h["Y"][keep], h["t"], h["geo"][keep]
        start, end = int(t[0]), int(t[-1])
        for origin in range(start + C.MIN_TRAIN_OBS - 1, end):
            train = t <= origin
            nobs = (~np.isnan(Y) & train[None]).sum(1)
            targets = t[t > origin]
            ok = nobs >= C.MIN_TRAIN_OBS
            sd = np.nanstd(Y[:, np.nonzero(train)[0].max()])
            _, last_y = S.last_obs(Y, t, ~np.isnan(Y) & train[None])
            P = {m: S.clip_domain(S.predict(Y, t, train, targets, m), h["pct"]) for m in S.METHODS}
            for k, ty in enumerate(targets):
                obs = Y[:, np.nonzero(t == ty)[0][0]]
                v = ok & ~np.isnan(obs)
                if not v.any():
                    continue
                df = pd.DataFrame(dict(feature=f, category=h["sub"], origin=origin, target=int(ty), horizon=int(ty - origin),
                                       geo_id=geo[v], observed=obs[v], origin_value=last_y[v], sd_origin=sd))
                for m in S.METHODS:
                    df[f"pred_{m}"] = P[m][v, k]
                out.append(df)
    return pd.concat(out, ignore_index=True)


def metrics(df: pd.DataFrame, by: list) -> pd.DataFrame:
    rows = []
    for key, d in df.groupby(by, sort=True):
        key = key if isinstance(key, tuple) else (key,)
        r = dict(zip(by, key)); r["n_predictions"] = len(d)
        for m in S.METHODS:
            e = d[f"pred_{m}"] - d.observed
            z = e / d.sd_origin.replace(0, np.nan)
            den = d[f"pred_{m}"].abs() + d.observed.abs()
            smape = np.where(den > 0, 2 * e.abs() / den.where(den > 0, 1), 0.0)
            dch = np.sign(d.observed - d.origin_value); pch = np.sign(d[f"pred_{m}"] - d.origin_value)
            moved = dch != 0
            r[f"{m}_std_mae"] = z.abs().mean(); r[f"{m}_std_rmse"] = np.sqrt((z ** 2).mean())
            r[f"{m}_std_abs_err_median"] = z.abs().median()
            r[f"{m}_std_abs_err_q25"] = z.abs().quantile(0.25); r[f"{m}_std_abs_err_q75"] = z.abs().quantile(0.75)
            r[f"{m}_smape_pct"] = 100 * float(np.mean(smape))
            if m != "naive":
                r[f"{m}_directional_accuracy"] = float((pch[moved] == dch[moved]).mean()) if moved.any() else np.nan
        r["ols_skill_vs_naive"] = 1 - r["ols_std_mae"] / r["naive_std_mae"]
        rows.append(r)
    return pd.DataFrame(rows)


def native_units(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for f, d in df.groupby("feature", sort=False):
        r = dict(feature=f, category=d.category.iloc[0], n_predictions=len(d))
        for m in ("ols", "naive"):
            e = d[f"pred_{m}"] - d.observed
            r[f"{m}_mae"] = e.abs().mean(); r[f"{m}_rmse"] = np.sqrt((e ** 2).mean())
        r["ols_skill_vs_naive"] = 1 - r["ols_mae"] / r["naive_mae"]
        rows.append(r)
    return pd.DataFrame(rows)


def ranking_test(base, prim: pd.DataFrame) -> pd.DataFrame:
    from dynamic_topsis import weighting
    from dynamic_topsis.topsis import topsis
    crit = base["crit"]; feats = list(crit.feature)
    dirs = base["directions"].loc[feats]
    d = prim[prim.target == 2024]
    obs = d.pivot(index="geo_id", columns="feature", values="observed").reindex(columns=feats)
    cities = obs.index[obs.notna().all(1)]
    o = topsis(obs.loc[cities], weighting.effective(weighting.step_weights(obs.loc[cities], crit)), dirs)["scores"]
    rows = []
    for m in S.METHODS:
        pm = d.pivot(index="geo_id", columns="feature", values=f"pred_{m}").reindex(index=cities, columns=feats)
        p = topsis(pm, weighting.effective(weighting.step_weights(pm, crit)), dirs)["scores"]
        rows.append(dict(method=m, label=S.METHOD_LABEL[m], cities=len(cities), origin=2019, target=2024,
                         kendall_tau=kendalltau(o["rank"], p["rank"].reindex(o.index)).statistic,
                         top1_match=p.index[0] == o.index[0], observed_top=M.short_name(base["names"], o.index[0]),
                         predicted_top=M.short_name(base["names"], p.index[0]),
                         top10_overlap=len(set(o.index[:10]) & set(p.index[:10]))))
    return pd.DataFrame(rows)


def fig_backtest(prim: pd.DataFrame, by_h: pd.DataFrame):
    import matplotlib.pyplot as plt
    C.apply_style()
    fig = plt.figure(figsize=(C.FULL_W, 3.3))
    gs = fig.add_gridspec(2, 6, width_ratios=[1, 1, 1, 1, 0.45, 2.7], wspace=0.12, hspace=0.45,
                          left=0.07, right=0.99, top=0.82, bottom=0.15)
    d = prim[prim.horizon == 5].copy()
    mu = d.groupby("feature")["observed"].transform("mean")
    d["zo"] = (d.observed - mu) / d.sd_origin; d["zp"] = (d.pred_ols - mu) / d.sd_origin
    lim = (-3, 4)
    for i, cat in enumerate(C.CATEGORIES):
        ax = fig.add_subplot(gs[i // 4, i % 4])
        c = d[d.category == cat]
        ax.scatter(c.zo.clip(*lim), c.zp.clip(*lim), s=1.2, color="#0072B2", alpha=0.25, lw=0, rasterized=True)
        ax.plot(lim, lim, color="black", lw=0.6)
        r = np.corrcoef(c.zo, c.zp)[0, 1]
        ax.set_xlim(lim); ax.set_ylim(lim); ax.set_xticks([-2, 0, 2]); ax.set_yticks([-2, 0, 2])
        ax.tick_params(labelsize=7, length=2)
        if i % 4:
            ax.set_yticklabels([])
        if i < 4:
            ax.set_xticklabels([])
        ax.set_title(C.CAT_SHORT[cat], fontsize=8, pad=2)
        ax.text(0.04, 0.96, f"r = {r:.2f}", transform=ax.transAxes, fontsize=7, va="top")
        ax.set_aspect("equal")
    fig.text(0.30, 0.035, "Observed 2024 (standardised)", ha="center", fontsize=8.5)
    fig.text(0.006, 0.48, "Predicted from ≤ 2019 (standardised)", rotation=90, va="center", fontsize=8.5)
    fig.text(0.07, 0.885, "(a) 5-year hold-out: fit ≤ 2019, predict 2024", fontsize=8.5)
    ax = fig.add_subplot(gs[:, 5])
    s = by_h.sort_values("horizon")
    for m, col, lab in [("ols", "#0072B2", "Model: OLS trend"), ("naive", "#D55E00", "No change (last value)")]:
        ax.fill_between(s.horizon, s[f"{m}_std_abs_err_q25"], s[f"{m}_std_abs_err_q75"], color=col, alpha=0.15, lw=0)
        ax.plot(s.horizon, s[f"{m}_std_abs_err_median"], color=col, marker="o", ms=2.8, lw=1.3, label=lab)
    ax.axvspan(5.5, 10.5, color="#F2F2F2", zorder=0)
    ax.text(8, ax.get_ylim()[1] * 0.97, "h > 5: ≤ 5 origins\n(h = 10: one origin)", ha="center", va="top", fontsize=7.5, color="#444444")
    ax.set_xlim(0.5, 10.5); ax.set_xticks(range(1, 11))
    ax.set_xlabel("Horizon h (years); h = 11\u201315 not testable", fontsize=8.5)
    ax.set_ylabel("|error| / cross-city s.d. (median, IQR)")
    ax.grid(axis="y"); ax.set_axisbelow(True)
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 0.86), fontsize=7.5)
    ax.set_title("(b) Rolling-origin error by horizon", fontsize=8.5, loc="left")
    sk = by_h.set_index("horizon").ols_skill_vs_naive
    better = (sk > 0).sum()
    msg = (f"The trend forecasts are less accurate than assuming no change at every horizon (skill {sk.min():.2f} to {sk.max():.2f})"
           if better == 0 else f"The trend forecasts beat a no-change forecast at {better} of {len(sk)} horizons")
    fig.suptitle(msg.replace("-0", "−0"), x=0.01, ha="left", fontsize=9.5, y=0.995)
    C.save(fig, "fig_9-5_backtest")
    plt.close(fig)


def main(ctx):
    base = ctx["base"]
    H = S.history_arrays(base)
    df = predictions(base, H)
    prim = df[df.origin == 2019]
    by_h = metrics(df, ["horizon"]); by_h.to_csv(C.RES / "9-5_rolling_origin_by_horizon.csv", index=False)
    metrics(df, ["category", "horizon"]).to_csv(C.RES / "9-5_rolling_origin_by_category_horizon.csv", index=False)
    metrics(prim, ["category"]).to_csv(C.RES / "9-5_holdout_by_category.csv", index=False)
    metrics(prim, ["horizon"]).to_csv(C.RES / "9-5_holdout_by_horizon.csv", index=False)
    metrics(prim.assign(all="all"), ["all"]).to_csv(C.RES / "9-5_holdout_overall.csv", index=False)
    native_units(prim).to_csv(C.RES / "9-5_holdout_native_units_by_criterion.csv", index=False)
    ranking_test(base, prim).to_csv(C.RES / "9-5_ranking_test_2024.csv", index=False)
    df.groupby("horizon").agg(origins=("origin", "nunique"), predictions=("observed", "size"),
                              criteria=("feature", "nunique")).reset_index().to_csv(C.RES / "9-5_horizon_coverage.csv", index=False)
    d5 = prim[prim.horizon == 5]
    pd.DataFrame([dict(category=c, n=len(g), r_pred_vs_obs=np.corrcoef((g.observed - g.groupby("feature")["observed"].transform("mean")) / g.sd_origin,
                                                                        (g.pred_ols - g.groupby("feature")["observed"].transform("mean")) / g.sd_origin)[0, 1])
                  for c, g in d5.groupby("category")]).to_csv(C.RES / "9-5_holdout_h5_correlation.csv", index=False)
    fig_backtest(prim, by_h)
    print("9.5 done")


if __name__ == "__main__":
    import s9_0_baseline
    main(s9_0_baseline.main())

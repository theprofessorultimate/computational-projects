"""Model selection: target choice, Optuna tuning, ensembling, final adoption.

All decisions use the Part 2 harness metrics and are made on the VALIDATION
folds only. The last 12 months of labeled snapshots (holdout) is evaluated
exactly once, at the end.
"""

from __future__ import annotations

import logging
import statistics
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd

import config
import evaluation as ev

log = logging.getLogger("stock_screener.selection")

DTYPE_KEYS = ["max_depth", "learning_rate", "min_child_weight", "subsample",
              "colsample_bytree", "reg_lambda"]


# ---------------------------------------------------------------------------
# Splits
# ---------------------------------------------------------------------------
def split_holdout(label_dates: pd.DatetimeIndex, months: int = config.HOLDOUT_MONTHS):
    dates = pd.DatetimeIndex(sorted(label_dates))
    if len(dates) < 2 * months:
        raise RuntimeError(
            f"Need at least {2 * months} labeled months for a {months}-month holdout; "
            f"have {len(dates)}.")
    hold = dates[-months:]
    val = dates[: -months]
    return val, hold, dates


def frame_for_target(F: pd.DataFrame, target: str) -> pd.DataFrame:
    return F.dropna(subset=[target])


# ---------------------------------------------------------------------------
# Target choice (Part 3c): pick the training target with the best validation IC
# ---------------------------------------------------------------------------
def choose_target(F: pd.DataFrame, folds, outcome: str = config.OUTCOME_EXCESS,
                  params: dict | None = None) -> tuple[str, pd.DataFrame]:
    """Compare candidate targets (raw / CSF-rank / risk-adjusted) on the SAME
    Part 2 metric: date-weighted mean IC of the forward excess return."""
    p = params or dict(config.MODEL_PARAMS)
    rows = []
    best_target, best_ic = None, -1e9
    for target in config.TARGETS:
        t0 = time.time()
        producer = ev.PooledXGB(target, p, seed=42)
        rep = ev.run_walkforward(f"xgb[{target}]", producer, F, folds, outcome=outcome)
        rows.append(rep.summary_row())
        log.info("target %-9s mean_ic=%.4f  t=%.2f  spread=%.4f (%.1fs)",
                 target, rep.mean_ic, rep.tstat, rep.spread, time.time() - t0)
        if rep.mean_ic > best_ic:
            best_ic, best_target = rep.mean_ic, target
    log.info("Chosen training target: %s (best validation mean IC=%.4f)", best_target, best_ic)
    return best_target, pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Optuna tuning (Part 3d) - objective = date-weighted mean IC on validation folds
# ---------------------------------------------------------------------------
def tune_xgb(F: pd.DataFrame, folds, target: str,
             outcome: str = config.OUTCOME_EXCESS,
             n_trials: int = config.TUNING_TRIALS, run_id: str = "", seed: int = 9):
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    def objective(trial):
        p = dict(config.MODEL_PARAMS)
        p.update(max_depth=trial.suggest_int("max_depth", 2, 5),
                 learning_rate=trial.suggest_float("learning_rate", 0.01, 0.10, log=True),
                 min_child_weight=trial.suggest_float("min_child_weight", 1.0, 10.0),
                 subsample=trial.suggest_float("subsample", 0.5, 1.0),
                 colsample_bytree=trial.suggest_float("colsample_bytree", 0.4, 1.0),
                 reg_lambda=trial.suggest_float("reg_lambda", 0.1, 20.0, log=True))
        rep = ev.run_walkforward("trial", ev.PooledXGB(target, p, seed=42),
                                 F, folds, outcome=outcome)
        trial.set_user_attr("std_ic", float(rep.std_ic) if rep.std_ic == rep.std_ic else 0.0)
        trial.set_user_attr("n_dates", int(rep.n_dates))
        trial.set_user_attr("tstat", float(rep.tstat) if rep.tstat == rep.tstat else 0.0)
        trial.set_user_attr("spread", float(rep.spread) if rep.spread == rep.spread else 0.0)
        return rep.mean_ic

    sampler = optuna.samplers.TPESampler(seed=seed, n_startup_trials=10)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

    trials_df = _trials_frame(study.trials, run_id)
    trials_df.to_csv(config.TRIALS_FILE, index=False)
    best = study.best_params
    return study, best, trials_df


def _trials_frame(trials, run_id: str) -> pd.DataFrame:
    rows = []
    for t in trials:
        row = {k: t.params.get(k) for k in DTYPE_KEYS}
        row.update(run_id=run_id, trial=t.number,
                   mean_ic=round(t.value, 4) if t.value is not None else None,
                   std_ic=round(t.user_attrs.get("std_ic", 0.0), 4),
                   n_dates=t.user_attrs.get("n_dates"),
                   tstat=round(t.user_attrs.get("tstat", 0.0), 3),
                   spread=round(t.user_attrs.get("spread", 0.0), 4),
                   complexity=_complexity_score(t.params))
        rows.append(row)
    return pd.DataFrame(rows)


def _complexity_score(p: dict) -> float:
    """Coarse simplicity proxy: shallower trees and stronger regularization win."""
    return (float(p.get("max_depth", 3)) * 100
            + float(p.get("learning_rate", 0.03)) * 1000
            + float(p.get("reg_lambda", 2)) * 1
            - float(p.get("min_child_weight", 3)) * 2)


def simplest_within_1se(trials_df: pd.DataFrame, study=None) -> dict:
    """Prefer the simplest config within one std-error of the best trial."""
    df = trials_df.dropna(subset=["mean_ic"])
    if df.empty:
        raise RuntimeError("No completed trials.")
    best = df.loc[df["mean_ic"].idxmax()]
    std = float(best["std_ic"]) if best["std_ic"] == best["std_ic"] else 0.0
    n = max(1, int(best["n_dates"]))
    se = std / np.sqrt(n)
    threshold = best["mean_ic"] - se
    cands = df[df["mean_ic"] >= threshold - 1e-9].sort_values(["complexity", "mean_ic"],
                                                              ascending=[True, False])
    row = cands.iloc[0]
    chosen = {k: float(row[k]) for k in DTYPE_KEYS}
    chosen["max_depth"] = int(chosen["max_depth"])  # XGBoost requires int
    log.info("Best trial mean_ic=%.4f; one-SE band ±%.4f; picked simplest within band: %s",
             best["mean_ic"], se, chosen)
    return chosen


def best_params_from_study(study=None, trials_df=None) -> dict:
    """Fallback: exact best trial."""
    df = trials_df.dropna(subset=["mean_ic"])
    row = df.loc[df["mean_ic"].idxmax()]
    params = {k: float(row[k]) for k in DTYPE_KEYS}
    params["max_depth"] = int(params["max_depth"])
    return params


# ---------------------------------------------------------------------------
# Ensemble (Part 3e): average 5 random-seed fits of the chosen config
# ---------------------------------------------------------------------------
class EnsembleProducer:
    def __init__(self, target: str, params: dict, seeds: list[int] | None = None):
        self.target = target
        self.params = params
        self.seeds = seeds or list(config.ENSEMBLE_SEEDS)

    def fit_predict(self, tr: pd.DataFrame, te: pd.DataFrame) -> pd.Series:
        acc = None
        for seed in self.seeds:
            prod = ev.PooledXGB(self.target, self.params, seed=seed)
            p = prod.fit_predict(tr, te)
            acc = p.to_numpy(dtype=float) if acc is None else acc + p.to_numpy(dtype=float)
        return pd.Series(acc / len(self.seeds), index=te.index)


# ---------------------------------------------------------------------------
# Feature pruning (Part 3b): drop clearly useless features, keep IC
# ---------------------------------------------------------------------------
def prune_features(F: pd.DataFrame, val_dates: pd.DatetimeIndex, folds, target: str,
                   params: dict, outcome: str = config.OUTCOME_EXCESS) -> list[str]:
    """Importance-guided pruning: drop features whose gain is near zero as long
    as validation IC does not degrade meaningfully. Importances are computed on
    VALIDATION data only so the holdout stays untouched."""
    base = ev.run_walkforward("all-features", ev.PooledXGB(target, params, seed=42),
                              F, folds, outcome=outcome)
    imp = _validation_importances(F, val_dates, target, params)
    norm = imp["gain"] / max(float(imp["gain"].max()), 1e-12)
    drop = sorted(imp.index[norm < 0.015].tolist())
    if not drop:
        log.info("Feature importances (gain):\n%s", imp.to_string())
        log.info("No low-importance features to drop; keeping all %d features.", len(config.FEATURES))
        save_importances(imp)
        return list(config.FEATURES)

    reduced = [f for f in config.FEATURES if f not in drop]
    Fsub = F[[c for c in F.columns if c not in drop]]
    rep = _run_with_features(Fsub, reduced, folds, target, params, outcome)
    keep = reduced
    if rep.mean_ic + 0.5 * _se_of(base) < base.mean_ic:
        log.info("Pruning hurt validation IC (%.4f -> %.4f after dropping %s); keeping all features.",
                 base.mean_ic, rep.mean_ic, drop)
        keep = list(config.FEATURES)
    else:
        log.info("Dropped %d low-importance features %s; IC %.4f -> %.4f (kept).",
                 len(drop), drop, base.mean_ic, rep.mean_ic)
    save_importances(imp)
    return keep


def _se_of(rep: ev.Report) -> float:
    if rep.std_ic != rep.std_ic or rep.n_dates < 2:
        return 0.0
    return rep.std_ic / np.sqrt(rep.n_dates)


def _run_with_features(Fsub: pd.DataFrame, feats: list[str], folds, target, params, outcome):
    saved = config.FEATURES
    config.FEATURES = feats
    try:
        return ev.run_walkforward("pruned", ev.PooledXGB(target, params, seed=42),
                                  Fsub, folds, outcome=outcome)
    finally:
        config.FEATURES = saved


def _validation_importances(F, val_dates, target, params) -> pd.DataFrame:
    """Fit on all VALIDATION rows (never the holdout) and report gain importances."""
    import xgboost as xgb
    train = F.loc[pd.DatetimeIndex([d for d in val_dates if d in F.index.get_level_values("date")])]
    X = train[config.FEATURES].to_numpy(dtype=float)
    y = train[target].to_numpy(dtype=float)
    mask = ~np.isnan(y)
    p = dict(params)
    p.update(random_state=42, nthread=-1, tree_method="hist")
    p.pop("early_stopping_rounds", None)
    p.pop("n_estimators", None)
    bst = xgb.train(p, xgb.DMatrix(X[mask], label=y[mask],
                                   feature_names=config.FEATURES),
                    num_boost_round=500, verbose_eval=False)
    g = bst.get_score(importance_type="gain")
    imp = pd.DataFrame({"gain": [g.get(f, 0.0) for f in config.FEATURES]},
                       index=config.FEATURES).sort_values("gain", ascending=False)
    return imp


def save_importances(imp: pd.DataFrame) -> None:
    config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    imp.copy().to_csv(config.IMPORTANCES_FILE)


# ---------------------------------------------------------------------------
# Part 1: model selection from VALIDATION results only.
# ---------------------------------------------------------------------------
HOLDOUT = "holdout"
CANDIDATES = ["ridge", "xgb_default", "ensemble_tuned"]
SIMPLE_TO_COMPLEX = ["ridge", "xgb_default", "ensemble_tuned"]


def select_model(validation_results: list[ev.Report]) -> str:
    """Pick the production model from OUT-OF-SAMPLE VALIDATION results only.

    This function takes NO holdout arguments and cannot peek at the final
    12 months. Candidates are ridge, xgb_default, ensemble_tuned; the two
    heuristics (low_vol, momentum) are reported elsewhere but are never
    candidates. Metric = date-weighted mean IC on the validation dates against
    the RAW 63-day excess return (y_excess). Parsimony: among models within
    0.5 std-errors (std_ic / sqrt(n_dates)) of the best candidate, pick the
    simplest (ridge < xgb_default < ensemble_tuned).
    """
    cands = [r for r in validation_results if r.name in CANDIDATES]
    if not cands:
        raise RuntimeError("select_model needs ridge/xgb_default/ensemble_tuned validation reports.")
    best = max(cands, key=lambda r: (r.mean_ic if r.mean_ic == r.mean_ic else -1e9))
    n = max(1, int(best.n_dates))
    se = (best.std_ic / np.sqrt(n)) if (best.std_ic == best.std_ic and best.n_dates > 1) else 0.0
    band = 0.5 * se
    log.info("Validation candidates (y_excess, %d dates, standard error of IC = %.4f, "
             "parsimony band = 0.5*SE = %.4f):", n, se, band)
    for name in SIMPLE_TO_COMPLEX:
        r = next((c for c in cands if c.name == name), None)
        if r is not None:
            log.info("  %-14s mean_ic=%.4f t=%.2f n=%d", name, r.mean_ic, r.tstat, r.n_dates)

    pick = best.name
    reason = (f"validation mean IC {best.mean_ic:.4f} is the best among candidates")
    for simpler in ["ridge", "xgb_default"]:
        r = next((c for c in cands if c.name == simpler), None)
        if r is not None and r.mean_ic == r.mean_ic and abs(best.mean_ic - r.mean_ic) <= band:
            pick, reason = simpler, (
                f"{best.name} ({best.mean_ic:.4f}) is within the parsimony band "
                f"({band:.4f}) of simpler {simpler} ({r.mean_ic:.4f}); picking the simpler model.")
            break
    log.info("SELECTED MODEL: %s -- %s", pick, reason)
    return pick


def holdout_producers(target: str, chosen_params: dict, default_params: dict) -> dict:
    """All five evaluator variants, evaluated on the holdout as a check only."""
    return {
        "low_vol": ev.SignalBaseline("low_vol", "vol_12m", sign=-1.0),
        "momentum_12_1": ev.SignalBaseline("momentum_12_1", "ret_12m", sign=1.0),
        "ridge": ev.PooledRidge(config.OUTCOME_EXCESS),
        "xgb_default": ev.PooledXGB(config.OUTCOME_EXCESS, default_params, seed=42),
        "ensemble_tuned": EnsembleProducer(target, chosen_params),
    }


def holdout_fold(F: pd.DataFrame, calendar: pd.DatetimeIndex):
    """Single fold over the last HOLDOUT_MONTHS labeled snapshots (check only)."""
    dates = pd.DatetimeIndex(sorted(F.index.get_level_values("date").unique()))
    hold = dates[-config.HOLDOUT_MONTHS:]
    cutoff = calendar.get_loc(hold[0]) - config.TRAIN_TEST_GAP_DAYS
    train_dates = pd.DatetimeIndex([d for d in dates if calendar.get_loc(d) < cutoff])
    return [(hold[0].year, train_dates, hold)], hold


def run_holdout_check(F: pd.DataFrame, calendar: pd.DatetimeIndex,
                      target: str, chosen_params: dict, default_params: dict):
    """Evaluate every model on the last 12 months as a POST-HOC CHECK ONLY.

    The IC table is printed and the selected model is flagged if its holdout
    IC is negative, but the production model is NEVER changed here.
    """
    fold, hold = holdout_fold(F, calendar)
    reps = [ev.run_walkforward(name, prod, F, fold, outcome=config.OUTCOME_EXCESS)
            for name, prod in holdout_producers(target, chosen_params, default_params).items()]
    summary = ev.make_summary(reps)
    log.info("HOLDOUT CHECK (%d dates, coarse check; NEVER used to select the model):", len(hold))
    for _, row in summary.iterrows():
        log.info("  %-14s IC=%.4f t=%.2f spread=%s n=%d",
                 row["model"], row["mean_ic"], row["tstat"], row["q5_q1_spread"], row["n_dates"])
    return reps, summary, hold


def run_selection(F: pd.DataFrame, calendar: pd.DatetimeIndex,
                  run_id: str = "") -> dict:
    """Full evaluation pipeline. ALL decisions use validation data only.

    Sequence: Part 2 baselines -> target choice (3c) -> feature pruning (3b)
    -> Optuna tuning (3d, TRIALS=40) -> 5-seed ensemble (3e) -> select_model(1)
    from validation only -> holdout evaluated ONCE as a check only.
    """
    t0 = time.time()
    dates = pd.DatetimeIndex(sorted(F.index.get_level_values("date").unique()))
    val_dates, hold_dates, _ = split_holdout(dates)
    folds = ev.purged_folds(val_dates, calendar)
    default_params = dict(config.MODEL_PARAMS)  # snapshot of the pre-tuning default

    # PART 2: baselines + current default XGB, raw excess outcome
    val_excess = [ev.run_walkforward(name, prod, F, folds, outcome=config.OUTCOME_EXCESS)
                  for name, prod in ev.baseline_producers("y_excess").items()]

    # PART 2 (second labeled table): risk-adjusted realized outcome
    val_riskadj = [ev.run_walkforward(name, prod, F, folds, outcome=config.OUTCOME_RISKADJ)
                   for name, prod in ev.baseline_producers("y_excess").items()]

    # PART 3c: choose the training target on validation IC (raw excess outcome)
    target, target_df = choose_target(F, folds, params=default_params)

    # PART 3b: importance-guided feature pruning on validation only
    config.FEATURES = prune_features(F, val_dates, folds, target, default_params)
    feats = list(config.FEATURES)
    F = F[[c for c in F.columns if c in feats or c in config.TARGETS]]

    # PART 3d: Optuna tuning on validation folds (40 trials)
    study, best_params, trials_df = tune_xgb(F, folds, target, run_id=run_id)
    chosen_params = simplest_within_1se(trials_df)

    # PART 3e: 5-seed ensemble of the chosen config, still on validation only
    ens_val = ev.run_walkforward("ensemble_tuned",
                                 EnsembleProducer(target, chosen_params),
                                 F, folds, outcome=config.OUTCOME_EXCESS)
    log.info("Ensemble (5 seeds, best of %d tuning trials) validation: mean_ic=%.4f "
             "t=%.2f spread=%.4f -- best-of-%d score is optimistic",
             config.TUNING_TRIALS, ens_val.mean_ic, ens_val.tstat, ens_val.spread,
             config.TUNING_TRIALS)

    val_reports = [r for r in val_excess if r.name in CANDIDATES]
    val_reports.append(ens_val)
    val_summary = ev.make_summary([*val_excess, ens_val])

    # PART 1: select the production model from VALIDATION ONLY (no holdout args).
    selected = select_model(val_reports)
    sel_rep = next(r for r in val_reports if r.name == selected)
    _warn_edge(sel_rep)
    log.info("Trials run for tuned model: %d (best-of-%d tuning score is optimistic).",
             len(trials_df), len(trials_df))

    # PART 1 (4): the holdout is a CHECK ONLY - never switches the model.
    hold_reports, hold_summary, hold = run_holdout_check(
        F, calendar, target, chosen_params, default_params)
    hold_sel = next((r for r in hold_reports if r.name == selected), None)
    if hold_sel is not None and (hold_sel.mean_ic < 0 or hold_sel.mean_ic != hold_sel.mean_ic):
        log.warning("WARNING: selected model (%s) has non-positive holdout mean IC "
                    "(%.4f on %d dates). The holdout is a coarse check only; the "
                    "model is NOT changed.", selected, hold_sel.mean_ic, hold_sel.n_dates)
    hold_riskadj, hold_summary_riskadj = _holdout_riskadj(
        F, calendar, target, chosen_params, default_params)

    params_if_xgboost = chosen_params if selected == "ensemble_tuned" else default_params
    meta = {
        "run_id": run_id,
        "universe_size": int(F.index.get_level_values("ticker").nunique()),
        "features": feats,
        "feature_fingerprint": feature_fingerprint(),
        "target": target,
        "tuning_trials": int(len(trials_df)),
        "chosen_params": chosen_params,
        "default_params": dict(default_params),
        "best_trial_params": best_params,
        "decision": selected,
        "reason": f"selected by select_model(validation_results) - {_selection_reason(val_reports, selected)}",
        "selected_val_mean_ic": round(float(sel_rep.mean_ic), 4),
        "selected_val_tstat": round(float(sel_rep.tstat), 3),
        "selected_val_n_dates": int(sel_rep.n_dates),
        "holdout_val_mean_ic": round(float(hold_sel.mean_ic), 4) if hold_sel else None,
        "holdout_n_dates": int(hold_sel.n_dates) if hold_sel else 0,
        "holdout_start": str(hold.min().date()),
        "params_if_xgboost": params_if_xgboost,
    }
    if selected in ("ensemble_tuned", "xgb_default"):
        adopt_default(params_if_xgboost, meta_extra={"run_id": run_id})
    return dict(
        meta=meta,
        target=target,
        chosen_params=chosen_params,
        best_params=best_params,
        decision=selected,
        trials_df=trials_df,
        val_reports_excess=val_excess,
        val_reports_riskadj=val_riskadj,
        val_summary=val_summary,
        val_riskadj=ev.make_summary(val_riskadj),
        hold_reports_excess=hold_reports,
        hold_reports_riskadj=hold_riskadj,
        hold_summary_excess=hold_summary,
        hold_summary_riskadj=hold_summary_riskadj,
        hold_excess=hold_summary,
        hold_riskadj=hold_summary_riskadj,
        default_params=default_params,
        folds=folds,
        run_time_s=round(time.time() - t0, 1),
    )


def _selection_reason(val_reports, selected) -> str:
    best = max(val_reports, key=lambda r: (r.mean_ic if r.mean_ic == r.mean_ic else -1e9))
    r = next(x for x in val_reports if x.name == selected)
    return (f"validation mean IC {r.mean_ic:.4f}; best candidate {best.name} "
            f"{best.mean_ic:.4f} (n={best.n_dates})")


def _warn_edge(sel_rep: ev.Report) -> None:
    """Warn with the SELECTED model's validation t-stat (was using the wrong
    baseline before). Plain-English message, plus the overlap-caveat."""
    t = sel_rep.tstat
    if t != t:  # NaN
        log.warning("Selected model has no meaningful validation t-stat.")
        return
    log.info("Selected model validation t-stat: %.3f (mean IC %.4f, %d dates).",
             t, sel_rep.mean_ic, sel_rep.n_dates)
    if abs(t) < 2.0:
        log.warning("The edge is statistically indistinguishable from zero "
                    "(selected model |t-stat| %.2f < 2). 63-day overlapping "
                    "windows make this t-stat OPTIMISTIC; treat this as a "
                    "screening signal, not a reliable alpha source.", abs(t))


def _holdout_riskadj(F, calendar, target, chosen_params, default_params):
    """Second, clearly-labeled table: same players scored vs risk-adjusted
    realized outcome on the holdout (check only, never used for selection)."""
    fold, _ = holdout_fold(F, calendar)
    reps = [ev.run_walkforward(name, prod, F, fold, outcome=config.OUTCOME_RISKADJ)
            for name, prod in holdout_producers(target, chosen_params, default_params).items()]
    return reps, ev.make_summary(reps)


def make_prediction_model(F: pd.DataFrame, target: str, params: dict,
                          mode: str) -> object:
    """Train the final scoring producer.

    mode='holdout':  train only on pre-holdout (purged) data -> used ONLY to
                     evaluate the holdout.
    mode='scoring':  train on ALL labeled data -> used for live scoring.
    """
    dates = pd.DatetimeIndex(sorted(F.index.get_level_values("date").unique()))
    if mode == "holdout":
        hold = dates[-config.HOLDOUT_MONTHS:]
        train = F.loc[pd.DatetimeIndex([d for d in dates if d < hold[0]])]
    else:
        train = F
    producer = ev.PooledXGB(target, params, seed=42, early_stop=False)
    X = train[config.FEATURES].to_numpy(dtype=float)
    y = train[target].to_numpy(dtype=float)
    mask = ~np.isnan(y)
    import xgboost as xgb
    p = dict(params)
    p.update(random_state=42, nthread=-1, tree_method="hist")
    p.pop("early_stopping_rounds", None)
    p.pop("n_estimators", None)
    bst = xgb.train(p, xgb.DMatrix(X[mask], label=y[mask],
                                   feature_names=config.FEATURES),
                    num_boost_round=int(params.get("n_estimators", 500)),
                    verbose_eval=False)
    return bst


def make_run_id() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def feature_fingerprint() -> str:
    import hashlib
    h = hashlib.sha1()
    h.update("|".join(config.FEATURES).encode())
    h.update("|".join(config.TARGETS).encode())
    return h.hexdigest()[:12]


def adopt_default(params: dict, meta_extra: dict | None = None) -> None:
    """Persist the chosen hyperparameters as the new in-code default."""
    cleaned = dict(params)
    cleaned.setdefault("random_state", 42)
    cleaned.setdefault("n_estimators", 500)
    cleaned.setdefault("early_stopping_rounds", 40)
    cleaned.setdefault("eval_metric", "rmse")
    config.MODEL_PARAMS.update(cleaned)
    log.info("Adopted hyperparameters as new default: %s", cleaned)


# ---------------------------------------------------------------------------
# Final scoring models (predict on the live cross-section)
# ---------------------------------------------------------------------------
class SignalScorer:
    """Baseline signal over a normalized feature column (score convention:
    higher = more attractive)."""

    def __init__(self, feature: str, sign: float):
        self.feature = feature
        self.sign = sign

    def score(self, live: pd.DataFrame) -> pd.Series:
        d = live.index.get_level_values("ticker")
        vals = pd.to_numeric(live.get(self.feature), errors="coerce").fillna(live[self.feature].median())
        return pd.Series((vals * self.sign).to_numpy(dtype=float), index=d, name="pred")


class RidgeScorer:
    """Ridge fit on all labeled data (used if ridge wins the holdout)."""

    def __init__(self, target: str = config.OUTCOME_EXCESS, alpha: float = 30.0, seed: int = 42):
        self.target = target
        self.alpha = alpha
        self.seed = seed
        from sklearn.linear_model import Ridge
        self.model = Ridge(alpha=alpha, random_state=seed)

    def fit(self, F: pd.DataFrame) -> "RidgeScorer":
        X = F[config.FEATURES].to_numpy(dtype=float)
        y = F[self.target].to_numpy(dtype=float)
        mask = ~np.isnan(y)
        self.model.fit(X[mask], y[mask])
        return self

    def score(self, live: pd.DataFrame) -> pd.Series:
        d = live.index.get_level_values("ticker")
        return pd.Series(self.model.predict(live[config.FEATURES].to_numpy(dtype=float)),
                         index=d, name="pred")


class XGBScorer:
    """Final predictive model: XGB fit on all labeled data, averaged over seeds.

    target = training target column, params = hyperparameters (n_estimators is
    respected - no early stopping since we train on all data).
    """

    def __init__(self, target: str, params: dict, seeds: list[int] | None = None,
                 n_estimators: int = 500):
        self.target = target
        self.params = params
        self.seeds = seeds or [42]
        self.n_estimators = n_estimators
        self.models: list = []

    def fit(self, F: pd.DataFrame) -> "XGBScorer":
        import xgboost as xgb
        X = F[config.FEATURES].to_numpy(dtype=float)
        y = F[self.target].to_numpy(dtype=float)
        mask = ~np.isnan(y)
        for seed in self.seeds:
            p = dict(self.params)
            p.update(random_state=seed, nthread=-1, tree_method="hist", objective="reg:squarederror")
            p.pop("early_stopping_rounds", None)
            p.pop("n_estimators", None)
            bst = xgb.train(p, xgb.DMatrix(X[mask], label=y[mask], feature_names=config.FEATURES),
                            num_boost_round=self.n_estimators, verbose_eval=False)
            self.models.append(bst)
        return self

    def score(self, live: pd.DataFrame) -> pd.Series:
        import xgboost as xgb
        dm = xgb.DMatrix(live[config.FEATURES].to_numpy(dtype=float),
                         feature_names=config.FEATURES)
        acc = np.zeros(dm.num_row())
        for bst in self.models:
            acc += bst.predict(dm)
        d = live.index.get_level_values("ticker")
        return pd.Series(acc / len(self.models), index=d, name="pred")


def scoring_model(decision: str, F: pd.DataFrame, target: str,
                  params: dict) -> object:
    """Build the scorer actually used to rank the live cross-section."""
    if decision == "ensemble_tuned":
        return XGBScorer(target, params, seeds=list(config.ENSEMBLE_SEEDS)).fit(F)
    if decision == "xgb_default":
        return XGBScorer(target, params, seeds=[42]).fit(F)
    if decision == "ridge":
        return RidgeScorer(config.OUTCOME_EXCESS).fit(F)
    if decision == "low_vol":
        return SignalScorer("vol_12m", -1.0)
    if decision == "momentum_12_1":
        return SignalScorer("ret_12m", 1.0)
    raise ValueError(f"Unknown adopted model decision: {decision}")
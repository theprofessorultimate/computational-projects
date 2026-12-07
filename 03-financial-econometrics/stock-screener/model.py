"""XGBoost model: walk-forward validation, target selection, final fit.

Use this only as a SCREENING TOOL. The historical signal in price-only
features is weak and noisy, and the output is not financial advice.

Walk-forward protocol (never random splits):
    For each test year Y: train on ALL snapshots dated at/before
    (first snapshot of Y minus a 63-trading-day gap), early-stop on a
    trailing time-ordered slice of the training window, then predict on
    the snapshots in year Y. The 63-day gap prevents training labels
    (forward 63d returns) from overlapping into the test period.

Fundamental snapshots are never used as features (they are not
point-in-time), so there is no lookahead from fundamentals.
"""

from __future__ import annotations

import hashlib
import json
import logging

import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.stats import spearmanr

import config

log = logging.getLogger("stock_screener.model")

GAP = pd.offsets.BDay(config.TRAIN_TEST_GAP_DAYS)


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def _info_coef(pred: np.ndarray, y: np.ndarray) -> float:
    """Spearman rank correlation (information coefficient) for one date."""
    mask = ~(np.isnan(pred) | np.isnan(y))
    p, t = pred[mask], y[mask]
    if len(p) < 5 or len(np.unique(p)) < 2 or len(np.unique(t)) < 2:
        return float("nan")
    rho, _ = spearmanr(p, t)
    return float(rho)


def _quintile_means(pred: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Mean realized target in the top vs bottom prediction quintile."""
    mask = ~(np.isnan(pred) | np.isnan(y))
    p, t = pred[mask], y[mask]
    if len(p) < 10:
        return float("nan"), float("nan")
    cut = pd.qcut(pd.Series(p), 5, labels=False, duplicates="drop")
    top = t[cut == cut.max()]
    bot = t[cut == cut.min()]
    has = len(top) > 0 and len(bot) > 0
    return (float(top.mean()), float(bot.mean())) if has else (float("nan"), float("nan"))


def evaluate_year(pred: np.ndarray, y: np.ndarray, dates: np.ndarray) -> dict:
    """Per-date IC and quintile spread averaged over one test year."""
    per_date, tops, bots = [], [], []
    for date in np.unique(dates):
        m = dates == date
        ic = _info_coef(pred[m], y[m])
        if not np.isnan(ic):
            per_date.append(ic)
        top, bot = _quintile_means(pred[m], y[m])
        if not (np.isnan(top) or np.isnan(bot)):
            tops.append(top)
            bots.append(bot)

    def mean(vals):
        return float(np.mean(vals)) if vals else float("nan")

    return {
        "mean_ic": mean(per_date),
        "n_dates": len(per_date),
        "quintile_top": mean(tops),
        "quintile_bottom": mean(bots),
        "quintile_spread": (mean(tops) - mean(bots)) if bots else float("nan"),
    }


# ---------------------------------------------------------------------------
# Walk-forward validation
# ---------------------------------------------------------------------------
def _fit_fold(core_train: pd.DataFrame, core_val: pd.DataFrame, target_name: str):
    """Fit one XGBoost regressor with early stopping on time-ordered folds."""
    model = xgb.XGBRegressor(**config.MODEL_PARAMS)
    X_tr = core_train[config.FEATURES].to_numpy(dtype=float)
    y_tr = core_train[target_name].to_numpy(dtype=float)
    X_va = core_val[config.FEATURES].to_numpy(dtype=float)
    y_va = core_val[target_name].to_numpy(dtype=float)
    model.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
    return model


def walk_forward_validation(snap: pd.DataFrame) -> dict:
    """Expanding-window validation; one model per year per target variant.

    Returns metadata: per-year results, best iterations, and the chosen
    target (the variant with the higher average walk-forward IC).
    """
    dates = pd.DatetimeIndex(sorted(snap.index.get_level_values("date").unique()))
    years = sorted({d.year for d in dates})
    results = {t: {"by_year": {}, "best_iterations": []} for t in config.TARGETS}

    for year in years:
        year_mask = snap.index.get_level_values("date").year == year
        test = snap[year_mask].copy()
        if test.empty:
            continue
        first_test = dates[dates.year == year][0]
        train = snap[snap.index.get_level_values("date") <= (first_test - GAP)]
        train_dates = pd.DatetimeIndex(sorted(train.index.get_level_values("date").unique()))
        if len(train_dates) < config.MIN_TRAIN_SNAPSHOTS:
            log.info("  %d: skipped (only %d training snapshots)", year, len(train_dates))
            continue

        for target_name in config.TARGETS:
            y = train[target_name].dropna()
            if y.empty:
                continue
            core = train.loc[y.index]
            core_dates = pd.DatetimeIndex(sorted(core.index.get_level_values("date").unique()))
            n_val = min(config.EARLY_STOP_VAL_SNAPSHOTS, max(1, len(core_dates) // 4))
            val_dates = core_dates[-n_val:]
            tr_dates = core_dates[core_dates <= (val_dates[0] - GAP)]
            core_train = core.loc[list(tr_dates)]
            core_val = core.loc[list(val_dates)]
            if len(core_train) < 20:
                continue

            model = _fit_fold(core_train, core_val, target_name)
            best = getattr(model, "best_iteration", None) or config.MODEL_PARAMS["n_estimators"]

            y_test = test[target_name].dropna()
            test_ok = test.loc[y_test.index]
            if test_ok.empty:
                continue
            pred = model.predict(test_ok[config.FEATURES].to_numpy(dtype=float))
            r = evaluate_year(pred, test_ok[target_name].to_numpy(dtype=float),
                              test_ok.index.get_level_values("date").to_numpy())
            r["n_train"] = len(core_train)
            r["best_iteration"] = int(best)
            results[target_name]["by_year"][year] = r
            results[target_name]["best_iterations"].append(int(best))

        log.info("  %d: %s", year, ", ".join(
            f"{name}: IC {results[name]['by_year'][year]['mean_ic']:.3f}"
            for name in config.TARGETS if year in results[name]["by_year"]
        ))

    chosen = None
    for name in config.TARGETS:
        ics = [v["mean_ic"] for v in results[name]["by_year"].values() if v["mean_ic"] == v["mean_ic"]]
        results[name]["mean_ic_overall"] = float(np.mean(ics)) if ics else float("nan")
        results[name]["years_tested"] = sorted(results[name]["by_year"])
        if ics and (chosen is None or results[name]["mean_ic_overall"] > results[chosen]["mean_ic_overall"]):
            chosen = name
    results["chosen_target"] = chosen
    return results


# ---------------------------------------------------------------------------
# Final model
# ---------------------------------------------------------------------------
def train_final(snap: pd.DataFrame, target: str, validation: dict):
    """Train on all available data using the median best iteration seen."""
    data = snap[config.FEATURES + [target]].dropna(subset=[target])
    X = data[config.FEATURES].to_numpy(dtype=float)
    y = data[target].to_numpy(dtype=float)
    params = dict(config.MODEL_PARAMS)
    params.pop("early_stopping_rounds", None)
    best = validation[target].get("best_iterations") or []
    params["n_estimators"] = int(np.median(best)) if best else config.MODEL_PARAMS["n_estimators"]
    model = xgb.XGBRegressor(**params)
    model.fit(X, y)
    return model


def save_feature_importances(model) -> None:
    config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    imp = pd.DataFrame(
        {"feature": config.FEATURES, "importance": model.feature_importances_}
    ).sort_values("importance", ascending=False)
    imp.to_csv(config.IMPORTANCES_FILE, index=False)
    log.info("Feature importances written to %s", config.IMPORTANCES_FILE)


def fingerprint(snap: pd.DataFrame) -> str:
    dates = pd.DatetimeIndex(sorted(snap.index.get_level_values("date").unique()))
    feats = np.nan_to_num(snap[config.FEATURES].to_numpy(dtype=np.float32))
    content = hashlib.sha1(np.ascontiguousarray(feats).tobytes()).hexdigest()
    key = (
        ",".join(sorted(snap.index.get_level_values("ticker").unique())),
        ",".join(config.FEATURES),
        config.NORMALIZATION,
        ",".join(config.TARGETS),
        len(dates), str(dates.min()), str(dates.max()), len(snap),
        content,  # content hash: invalidates the model when data changes
    )
    return hashlib.sha1(repr(key).encode()).hexdigest()[:16]


def _clean(value):
    if isinstance(value, dict):
        return {k: _clean(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_clean(v) for v in value]
    if value is None or isinstance(value, (str, int, bool)):
        return value
    if isinstance(value, (float, np.floating)):
        return None if np.isnan(value) else round(float(value), 6)
    return value


def save_model(model, snap: pd.DataFrame, validation: dict, target: str) -> None:
    import joblib

    config.MODEL_DIR.mkdir(parents=True, exist_ok=True)
    config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, config.MODEL_FILE)
    meta = {
        "trained_at": pd.Timestamp.now().isoformat(),
        "fingerprint": fingerprint(snap),
        "target": target,
        "n_rows": len(snap),
        "validation": _clean(validation),
    }
    with open(config.MODEL_META_FILE, "w") as fh:
        json.dump(meta, fh, indent=2)
    log.info("Model saved to %s (target=%s, %d training rows)",
             config.MODEL_FILE, target, len(snap))
    return meta


def load_model(snap: pd.DataFrame):
    """Return (model, meta) if the cached model's fingerprint matches."""
    import os

    files_ok = os.path.exists(config.MODEL_FILE) and os.path.exists(config.MODEL_META_FILE)
    if not files_ok:
        return None, None
    try:
        with open(config.MODEL_META_FILE) as fh:
            meta = json.load(fh)
        if meta.get("fingerprint") != fingerprint(snap):
            log.info("Model fingerprint changed; training from scratch.")
            return None, None
        import joblib

        return joblib.load(config.MODEL_FILE), meta
    except Exception as exc:
        log.warning("Could not load cached model (%s); retraining.", exc)
        return None, None


def print_validation(meta: dict, warning: bool = False) -> None:
    """Human-readable summary of walk-forward results."""
    target = meta.get("target")
    validation = meta.get("validation", {})
    log.info("Model target: %s", target)
    for name in config.TARGETS:
        v = validation.get(name, {})
        by_year = v.get("by_year", {})
        if not by_year:
            continue
        mean_ic = v.get("mean_ic_overall", float("nan"))
        log.info("Target '%s': average IC across %d year(s) = %.4f",
                 name, len(by_year), mean_ic)
        for year in sorted(by_year):
            r = by_year[year]
            log.info("    %d: mean IC %.4f (%d dates), top-quintile %.3f vs bottom %.3f",
                     int(year), r.get("mean_ic", float("nan")), r.get("n_dates", 0),
                     r.get("quintile_top", float("nan")), r.get("quintile_bottom", float("nan")))
    if warning:
        log.warning("Signal is weak: the average walk-forward IC is below %.2f. "
                    "Treat rankings cautiously.", config.IC_WARNING_THRESHOLD)
    if config.TARGETS[0] in validation and config.TARGETS[1] in validation:
        log.info("Target comparison: '%s' mean IC %.4f, '%s' mean IC %.4f -> keeping '%s'",
                 config.TARGETS[0], validation[config.TARGETS[0]].get("mean_ic_overall", float("nan")),
                 config.TARGETS[1], validation[config.TARGETS[1]].get("mean_ic_overall", float("nan")),
                 target)


def ensure_model(snap: pd.DataFrame, force_retrain: bool):
    """Return (model, meta): load cache unless stale/fingerprint-mismatched."""
    if not force_retrain:
        model, meta = load_model(snap)
        if model is not None:
            print_validation(meta)
            return model, meta
    log.info("Training model with walk-forward validation ...")
    validation = walk_forward_validation(snap)
    for name in config.TARGETS:
        if validation[name]["by_year"]:
            ic = validation[name]["mean_ic_overall"]
            log.info("Walk-forward average IC for '%s': %.4f", name, ic)
    chosen = validation.get("chosen_target")
    if chosen is None:
        raise RuntimeError("Walk-forward validation produced no usable folds; "
                           f"need >= {config.MIN_TRAIN_SNAPSHOTS} training snapshots.")
    log.info("Selected target: '%s'", chosen)
    model = train_final(snap, chosen, validation)
    meta = save_model(model, snap, validation, chosen)
    save_feature_importances(model)
    print_validation(meta, warning=validation[chosen].get("mean_ic_overall", 1.0) < config.IC_WARNING_THRESHOLD)
    return model, meta
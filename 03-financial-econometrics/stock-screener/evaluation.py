"""Honest out-of-sample evaluation harness.

The last 12 months of labeled snapshots are held out as a final test set and
are NEVER touched during feature/target selection or hyperparameter search.
Everything is scored against the SAME realized outcomes: raw forward 63-day
excess return (primary) and risk-adjusted excess return (secondary, clearly
labeled).

NOTE ON t-STATS: forward 63-trading-day horizons overlap between consecutive
monthly snapshots, so per-date ICs are strongly autocorrelated and the
reported t-stat is OPTIMISTIC. Treat t > 2 as suggestive only, never proof.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

import config

log = logging.getLogger("stock_screener.evaluation")

MIN_IC_SAMPLE = 5  # min tickers per date to compute an IC


# ---------------------------------------------------------------------------
# Core metrics
# ---------------------------------------------------------------------------
def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    a = a - np.nanmean(a)
    b = b - np.nanmean(b)
    denom = np.sqrt((a @ a) * (b @ b))
    if denom == 0 or np.isnan(denom):
        return float("nan")
    return float((a @ b) / denom)


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    """Spearman rank correlation (ties averaged), NaN returned if empty."""
    x = x[~np.isnan(y)]
    y = y[~np.isnan(y)]
    x = x[~np.isnan(x)]
    if len(x) < MIN_IC_SAMPLE or np.all(np.isnan(x)) or np.all(np.isnan(y)):
        return float("nan")
    rx = pd.Series(x).rank(method="average").to_numpy()
    ry = pd.Series(y).rank(method="average").to_numpy()
    return _pearson(rx, ry)


@dataclass
class Report:
    """Out-of-sample evaluation for one model/baseline on one outcome."""

    name: str
    outcome: str  # y_excess or y_riskadj
    ic_by_date: pd.Series = field(default_factory=pd.Series)  # index=date
    per_year_ic: pd.Series = field(default_factory=pd.Series)
    per_year_n: pd.Series = field(default_factory=pd.Series)
    per_year_spread: pd.Series = field(default_factory=pd.Series)
    preds: pd.Series = field(default_factory=pd.Series)
    spreads: list[float] = field(default_factory=list)

    def __post_init__(self):
        ics = self.ic_by_date.dropna()
        self.n_dates = int(len(ics))
        self.mean_ic = float(ics.mean()) if len(ics) else float("nan")
        self.std_ic = float(ics.std(ddof=1)) if len(ics) > 1 else float("nan")
        if self.n_dates > 1 and self.std_ic == self.std_ic:
            self.tstat = float(self.mean_ic / (self.std_ic / np.sqrt(self.n_dates)))
        else:
            self.tstat = float("nan")
        self.pos_frac = float((ics > 0).mean()) if len(ics) else float("nan")
        good = [s for s in self.spreads if s == s and s != float("inf")]
        self.spread = float(np.mean(good)) if good else float("nan")

    # a grid-friendly summary row
    def summary_row(self) -> dict:
        return {
            "model": self.name,
            "outcome": self.outcome,
            "n_dates": self.n_dates,
            "mean_ic": _fmt(self.mean_ic),
            "std_ic": _fmt(self.std_ic),
            "tstat": _fmt(self.tstat),
            "pos_frac": _fmt(self.pos_frac),
            "q5_q1_spread": _fmt(self.spread),
        }


def _fmt(x: float, nd: int = 3) -> float:
    try:
        return round(float(x), nd)
    except (TypeError, ValueError):
        return float("nan")


# ---------------------------------------------------------------------------
# Evaluation driver
# ---------------------------------------------------------------------------
def evaluate_predictions(name: str, pred: pd.Series, frame: pd.DataFrame,
                         outcome: str) -> Report:
    """Score a prediction series against a realized outcome.

    pred:   Series indexed by (date, ticker) with predicted values.
    frame:  labeled frame indexed (date, ticker) with `outcome` (realized) values.
    """
    sub = pd.DataFrame({"pred": pred, "out": frame[outcome]}).replace(
        [float("inf"), -float("inf")], float("nan")
    ).dropna(subset=["pred", "out"])
    sub = sub[sub["pred"].map(lambda v: v == v)]  # drop NaN preds
    ic_by_date: dict = {}
    spread_ser: dict = {}
    for date, g in sub.groupby(level="date"):
        if len(g) < MIN_IC_SAMPLE:
            continue
        p = g["pred"].to_numpy(dtype=float)
        o = g["out"].to_numpy(dtype=float)
        ic_by_date[date] = spearman(p, o)
        spread = _quintile_spread(p, o)
        if spread == spread:
            spread_ser[date] = spread
    ics = pd.Series(ic_by_date, name="ic").sort_index()
    sp = pd.Series(spread_ser, name="spread").sort_index()
    ic_df = pd.concat([ics, sp], axis=1)
    years = ic_df.index.year.unique()
    rep = Report(
        name=name,
        outcome=outcome,
        ic_by_date=ics,
        per_year_ic=ic_df["ic"].groupby(ic_df.index.year).mean(),
        per_year_n=ic_df["ic"].groupby(ic_df.index.year).count(),
        per_year_spread=ic_df["spread"].groupby(ic_df.index.year).mean(),
        preds=sub["pred"],
        spreads=list(sp.values) if len(sp) else [],
    )
    return rep


def _quintile_spread(p: np.ndarray, o: np.ndarray) -> float:
    """Mean realized outcome of top quintile minus bottom quintile (per date)."""
    if len(p) < 10:
        return float("nan")
    pct = pd.Series(p).rank(pct=True, method="average").to_numpy()
    bin_ = np.clip(np.floor(pct * 5).astype(int), 0, 4)
    top = o[bin_ == 4]
    bot = o[bin_ == 0]
    if len(top) < 2 or len(bot) < 2:
        return float("nan")
    return float(top.mean() - bot.mean())


# ---------------------------------------------------------------------------
# Walk-forward folds (expanding window, time-ordered)
# ---------------------------------------------------------------------------
def purged_folds(dates: pd.DatetimeIndex, calendar: pd.DatetimeIndex,
                 gap: int = config.TRAIN_TEST_GAP_DAYS,
                 min_train: int = config.MIN_TRAIN_SNAPSHOTS):
    """Expanding-window folds per test year, keeping a `gap`-day purge gap.

    Training set = all dates whose calendar position is at least `gap` trading
    days before the first test date of the year. Yields (year, train, test).
    """
    dates = pd.DatetimeIndex(sorted(dates))
    pos = {d: calendar.get_loc(d) for d in dates}
    years = sorted(set(d.year for d in dates))
    folds = []
    for year in years:
        test = dates[[d.year == year for d in dates]]
        if not len(test):
            continue
        cutoff = pos[test[0]] - gap
        if cutoff < 0:
            continue
        train = pd.DatetimeIndex([d for d in dates if pos[d] < cutoff])
        if len(train) < min_train:
            continue
        folds.append((year, train, test))
    return folds


def run_walkforward(name: str, producer, frame: pd.DataFrame,
                    folds: list, outcome: str = config.OUTCOME_EXCESS,
                    verbose: bool = False) -> Report:
    """Fit `producer` on each fold's train, predict on test, evaluate once."""
    preds: dict = {}
    for year, train_dates, test_dates in folds:
        tr = frame.loc[train_dates]
        te = frame.loc[test_dates]
        p = producer.fit_predict(tr, te)
        preds.update(p.to_dict())
    idx = pd.MultiIndex.from_tuples(list(preds.keys()), names=["date", "ticker"])
    pred = pd.Series(list(preds.values()), index=idx).sort_index()
    rep = evaluate_predictions(name, pred, frame, outcome)
    if verbose:
        log.info("  %s: mean IC %.4f, t=%.2f, spread %.4f (%d dates)",
                 name, rep.mean_ic, rep.tstat, rep.spread, rep.n_dates)
    return rep


# ---------------------------------------------------------------------------
# Producers (fit + predict). All must accept (train_frame, test_frame).
# ---------------------------------------------------------------------------
class PooledXGB:
    """XGBoost on an arbitrary training target, early-stopped in time.

    The early-stopping slice is the last EARLY_STOP_VAL_SNAPSHOTS months of the
    train fold (in-sample, time-ordered). Params follow the sklearn names.
    """

    def __init__(self, target: str, params: dict, seed: int = 42,
                 early_stop: bool = True, n_jobs: int = -1):
        self.target = target
        self.params = params
        self.seed = seed
        self.early_stop = early_stop
        self.n_jobs = n_jobs

    def fit_predict(self, tr: pd.DataFrame, te: pd.DataFrame) -> pd.Series:
        import xgboost as xgb
        X = tr[config.FEATURES].to_numpy(dtype=float)
        y = tr[self.target].to_numpy(dtype=float)
        mask = ~np.isnan(y)
        X, y = X[mask], y[mask]
        Xte = te[config.FEATURES].to_numpy(dtype=float)
        if not len(X) or not len(Xte):
            return pd.Series(index=te.index, dtype=float)
        p = dict(self.params)
        p.update(random_state=self.seed, nthread=self.n_jobs,
                 tree_method="hist", eval_metric="rmse")
        p.pop("early_stopping_rounds", None)
        p.pop("n_estimators", None)

        dtest = xgb.DMatrix(Xte, feature_names=config.FEATURES)
        if self.early_stop:
            nval = max(1, int(config.EARLY_STOP_VAL_SNAPSHOTS))
            tr_months = tr.index.get_level_values("date").drop_duplicates().sort_values()
            val_dates = set(tr_months[-nval:])
            val_mask = np.array([d in val_dates for d in tr.index.get_level_values("date")]) & mask
            fit_mask = mask & ~np.array([d in val_dates for d in tr.index.get_level_values("date")])
            dtrain = xgb.DMatrix(X[fit_mask], label=y[fit_mask], feature_names=config.FEATURES)
            dval = xgb.DMatrix(X[val_mask], label=y[val_mask], feature_names=config.FEATURES)
            bst = xgb.train(
                p, dtrain,
                num_boost_round=5000,
                evals=[(dval, "val")],
                early_stopping_rounds=int(self.params.get("early_stopping_rounds", 40)),
                verbose_eval=False,
            )
            pred = bst.predict(dtest, iteration_range=(0, bst.best_iteration + 1))
        else:
            dtrain = xgb.DMatrix(X, label=y, feature_names=config.FEATURES)
            bst = xgb.train(p, dtrain, num_boost_round=int(self.params.get("n_estimators", 500)),
                            verbose_eval=False)
            pred = bst.predict(dtest)
        return pd.Series(pred, index=te.index)


class PooledRidge:
    """Ridge regression on the same normalized features (a linear baseline)."""

    def __init__(self, target: str, alpha: float = 30.0, seed: int = 42):
        self.target = target
        self.alpha = alpha
        self.seed = seed
        from sklearn.linear_model import Ridge
        self.model = Ridge(alpha=alpha, random_state=seed)

    def fit_predict(self, tr: pd.DataFrame, te: pd.DataFrame) -> pd.Series:
        X = tr[config.FEATURES].to_numpy(dtype=float)
        y = tr[self.target].to_numpy(dtype=float)
        mask = ~np.isnan(y)
        X, y = X[mask], y[mask]
        if not len(X):
            return pd.Series(index=te.index, dtype=float)
        self.model.fit(X, y)
        return pd.Series(self.model.predict(te[config.FEATURES].to_numpy(dtype=float)), index=te.index)


class SignalBaseline:
    """Static signal (e.g. low-vol, momentum) evaluated without fitting."""

    def __init__(self, name: str, feature: str, sign: float = 1.0):
        self.name = name
        self.feature = feature
        self.sign = sign

    def fit_predict(self, tr: pd.DataFrame, te: pd.DataFrame) -> pd.Series:
        s = te[self.feature].to_numpy(dtype=float) * self.sign
        return pd.Series(s, index=te.index)


# ---------------------------------------------------------------------------
# Baselines and helpers
# ---------------------------------------------------------------------------
def baseline_producers(target: str = config.OUTCOME_EXCESS) -> dict[str, object]:
    """The four Part 2 baselines. XGBoost 'current default' = pre-tuning params."""
    return {
        "low_vol": SignalBaseline("low_vol", "vol_12m", sign=-1.0),
        "momentum_12_1": SignalBaseline("momentum_12_1", "ret_12m", sign=1.0),
        "ridge": PooledRidge(target),
        "xgb_default": PooledXGB(target, config.MODEL_PARAMS, seed=42),
    }


def make_summary(reports: list[Report]) -> pd.DataFrame:
    rows = [r.summary_row() for r in reports if r.n_dates > 0]
    df = pd.DataFrame(rows)
    if "mean_ic" in df:
        df = df.sort_values("mean_ic", ascending=False)
    return df


def warn_low_tstat(reports: list[Report]) -> None:
    worst = min((abs(r.tstat) for r in reports if r.tstat == r.tstat), default=10.0)
    if worst < 2.0:
        log.warning(
            "Honest evaluation: the best model has |t-stat|≈%.2f on out-of-sample "
            "monthly IC (a statistically weak edge). The 63-day overlapping windows "
            "make this t-stat OPTIMISTIC. Treat this as a screening signal, not a "
            "reliable alpha source.", worst)
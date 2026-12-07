"""Price-derived features for the XGBoost model, sampled at month-ends.

NO data leakage:
- Every feature value at date t uses only prices/volumes up to t.
- Fundamental snapshots are NOT used here (they are not point-in-time).
- Features are normalized cross-sectionally across the universe per date.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

import config

log = logging.getLogger("stock_screener.features")


@dataclass
class Datasets:
    """Prepared modeling frames.

    train:  monthly snapshot rows (index: date, ticker) with normalized
            FEATURES plus raw targets y_excess / y_riskadj.
    live:   latest cross-section, normalized FEATURES (targets NaN).
    raw:    per-ticker raw values at the latest date used for risk filters
            and the dashboard (beta, vol_12m, max_dd, returns, close).
    dates:  snapshot dates used for training.
    as_of:  the latest trading date.
    """

    train: pd.DataFrame
    live: pd.DataFrame
    raw: pd.DataFrame
    dates: pd.DatetimeIndex
    as_of: pd.Timestamp


def build_daily_features(price_data: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, pd.DatetimeIndex]:
    """Build the daily cross-sectional panel of raw features.

    Returns (daily, calendar): daily is indexed by date with MultiIndex
    columns (ticker, feature) holding RAW (un-normalized) feature values.
    """
    tickers = [t for t in price_data if t != config.BENCHMARK]
    bench = config.BENCHMARK

    closes = pd.DataFrame({t: d["close"] for t, d in price_data.items()}).sort_index(axis=1)
    volumes = pd.DataFrame({t: d["volume"] for t, d in price_data.items()}).sort_index(axis=1)
    if bench not in closes:
        raise RuntimeError(f"Benchmark {bench} missing from price data.")
    if not tickers:
        raise RuntimeError("No tradable tickers in price data.")

    calendar = closes.dropna(how="all").index
    calendar = pd.DatetimeIndex(calendar)
    closes = closes.reindex(calendar).ffill(limit=5)
    volumes = volumes.reindex(calendar).ffill(limit=5)

    ret = closes / closes.shift(1) - 1.0

    ret_1m = closes / closes.shift(21) - 1.0
    ret_3m = closes / closes.shift(63) - 1.0
    ret_6m = closes / closes.shift(126) - 1.0

    dvol = ret.where(ret < 0.0)  # keep only negative daily returns
    dollar_vol = closes * volumes

    raw = {
        "ret_1m": ret_1m,
        "rev_1m": -ret_1m,  # 1-month reversal
        "ret_3m": ret_3m,
        "ret_6m": ret_6m,
        "mom_6_1": ret_6m - ret_1m,  # 6-1 month momentum
        # 12-month momentum skipping the most recent month
        "ret_12m": closes.shift(21) / closes.shift(252) - 1.0,
        "vol_3m": ret.rolling(63, min_periods=32).std() * np.sqrt(252.0),
        "vol_12m": ret.rolling(252, min_periods=126).std() * np.sqrt(252.0),
        "dvol_12m": dvol.rolling(252, min_periods=126).std() * np.sqrt(252.0),
        "skew_6m": ret.rolling(126, min_periods=63).skew(),
        "max1d_3m": ret.rolling(63, min_periods=32).max(),
        "beta": _rolling_beta(ret, ret[bench]),
        "resid_vol": _residual_vol(ret, ret[bench]),
        "max_dd": _rolling_max_drawdown(closes, window=252),
        "vol_trend": (
            volumes.rolling(20, min_periods=10).mean()
            / volumes.rolling(120, min_periods=60).mean()
        ),
        "liq_trend": (
            dollar_vol.rolling(20, min_periods=10).mean()
            / dollar_vol.rolling(120, min_periods=60).mean()
        ),
        "dist_52w": closes / closes.rolling(252, min_periods=126).max() - 1.0,
    }

    # Forward excess return (per-ticker fwd 63d minus SPY fwd 63d).
    fwd = closes.shift(-config.HORIZON_DAYS) / closes - 1.0
    raw["y_excess"] = fwd.sub(fwd[bench], axis=0)
    raw["y_riskadj"] = raw["y_excess"] / raw["vol_12m"]
    # Cross-sectional rank of the future excess return (a target variant).
    raw["y_rank"] = raw["y_excess"].rank(axis=1, pct=True)

    frames = {t: pd.DataFrame({f: raw[f][t] for f in config.FEATURES + config.TARGETS}) for t in tickers}
    daily = pd.concat(frames, axis=1).sort_index(axis=1)
    daily.columns.names = ["ticker", "feature"]
    return daily, calendar


def _rolling_beta(ret: pd.DataFrame, bench_ret: pd.Series) -> pd.DataFrame:
    """Rolling 12-month (252d) beta of each column against the benchmark."""
    window, min_periods = 252, 126
    ma = ret.rolling(window, min_periods=min_periods).mean()
    ma_b = bench_ret.rolling(window, min_periods=min_periods).mean()
    ma_prod = ret.mul(bench_ret, axis=0).rolling(window, min_periods=min_periods).mean()
    var_b = (
        (bench_ret ** 2).rolling(window, min_periods=min_periods).mean() - ma_b ** 2
    )
    cov = ma_prod - ma.mul(ma_b, axis=0)
    return cov.div(var_b, axis=0)


def _residual_vol(ret: pd.DataFrame, bench_ret: pd.Series) -> pd.DataFrame:
    """12-month idiosyncratic volatility: std of residuals vs the benchmark.

    Uses the identity residual_sd = total_sd * sqrt(1 - rho^2), where rho is the
    12-month rolling correlation between the stock and benchmark daily returns.
    """
    window, min_periods = 252, 126
    ma = ret.rolling(window, min_periods=min_periods).mean()
    mab = bench_ret.rolling(window, min_periods=min_periods).mean()
    std = ret.rolling(window, min_periods=min_periods).std()
    stdb = bench_ret.rolling(window, min_periods=min_periods).std()
    cov = (
        ret.mul(bench_ret, axis=0).rolling(window, min_periods=min_periods).mean()
        - ma.mul(mab, axis=0)
    )
    rho = cov / (std * stdb.clip(lower=1e-9))
    resid = std * np.sqrt((1.0 - rho.clip(-1.0, 1.0) ** 2).clip(lower=0.0))
    return resid * np.sqrt(252.0)


def _rolling_max_drawdown(closes: pd.DataFrame, window: int) -> pd.DataFrame:
    """Exact trailing-window max drawdown via a sliding window of prices."""
    arr = closes.to_numpy().T  # (n_tickers, n_days)
    n_days = arr.shape[1]
    out = np.full_like(arr, np.nan)
    if n_days >= window:
        wins = sliding_window_view(arr, window, axis=1)  # (n_tickers, nd-win+1, win)
        peaks = np.maximum.accumulate(wins, axis=2)
        dd = (wins / peaks - 1.0).min(axis=2)
        out[:, window - 1:] = dd
    return pd.DataFrame(out, index=closes.columns, columns=closes.index).T


def month_end_dates(calendar: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Last trading day of each month present in the calendar."""
    s = pd.Series(np.ones(len(calendar)), index=calendar)
    ends = s.groupby(calendar.to_period("M")).idxmax()
    return pd.DatetimeIndex(sorted(ends.values))


# ---------------------------------------------------------------------------
# Snapshot / live extraction
# ---------------------------------------------------------------------------
def prepare_datasets(
    daily: pd.DataFrame,
    calendar: pd.DatetimeIndex,
    price_data: dict[str, pd.DataFrame],
) -> Datasets:
    """Extract monthly training snapshots and the latest live cross-section."""
    snapshot_dates = month_end_dates(calendar)
    as_of = calendar.max()

    train = _normalize(daily.loc[snapshot_dates])
    live = _normalize(daily.loc[[as_of]])

    tickers = list(daily.columns.get_level_values(0).unique())
    closes = pd.DataFrame({t: d["close"] for t, d in price_data.items()}).sort_index(axis=1)
    closes = closes.reindex(daily.index).ffill(limit=5).loc[as_of]

    raw = pd.DataFrame(
        {
            "close": closes,
            "beta": _raw_col(daily, as_of, "beta", tickers),
            "vol_12m": _raw_col(daily, as_of, "vol_12m", tickers),
            "max_dd": _raw_col(daily, as_of, "max_dd", tickers),
            "ret_3m": _raw_col(daily, as_of, "ret_3m", tickers),
            "ret_12m": _raw_col(daily, as_of, "ret_12m", tickers),
        }
    )
    return Datasets(train=train, live=live, raw=raw, dates=snapshot_dates, as_of=as_of)


def _raw_col(daily: pd.DataFrame, as_of: pd.Timestamp, feature: str,
             tickers: list[str]) -> pd.Series:
    return pd.Series({t: daily.loc[as_of, (t, feature)] for t in tickers}, name=feature)


def _normalize(frame: pd.DataFrame) -> pd.DataFrame:
    """Stack (date, ticker), normalize FEATURES cross-sectionally per date.

    Raw targets and the benchmark row are dropped from the returned frame.
    """
    frame.index.name = "date"
    stacked = frame.stack(level="ticker")  # index (date, ticker), cols features+targets

    feats = stacked[config.FEATURES]
    if config.NORMALIZATION == "zscore":
        norm = feats.groupby(level="date").transform(
            lambda x: (x - x.mean()) / x.std(ddof=1).replace(0, np.nan)
        )
    else:
        norm = feats.groupby(level="date").rank(pct=True)

    present = norm.notna().sum(axis=1)
    keep = present >= config.MIN_FEATURES_PRESENT
    norm = norm[keep]

    if config.NORMALIZATION == "zscore":
        norm = norm.fillna(0.0)  # cross-sectional mean after z-scoring
    else:
        norm = norm.fillna(0.5)  # cross-sectional median after ranking

    targets = stacked.loc[keep, list(config.TARGETS)]
    out = norm.join(targets)
    out = out[~out.index.get_level_values("ticker").isin([config.BENCHMARK])]
    return out


def prediction_frame(model, live: pd.DataFrame) -> pd.Series:
    """Model score for the latest cross-section (ticker -> score).

    `model` may be a classic .predict(X) object or a scorer with a
    .score(live) method (needed for signal baselines adopted at holdout time).
    """
    if hasattr(model, "score") and callable(getattr(model, "score")):
        return model.score(live)
    X = live[config.FEATURES].to_numpy(dtype=float)
    d = live.index.get_level_values("ticker")
    import xgboost as xgb
    if isinstance(model, xgb.Booster):
        preds = model.predict(xgb.DMatrix(X, feature_names=config.FEATURES))
    else:
        preds = model.predict(X)
    return pd.Series(preds, index=d, name="pred")
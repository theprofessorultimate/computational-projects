"""Beta diagnostics and the Blume-adjusted 3-year weekly risk beta.

Alignment rules (per the beta-diagnostics note):
  * prices are already auto-adjust-adjusted by data.py (auto_adjust=True);
  * timestamps are made tz-naive and normalized to midnight before any join;
  * per-series pct_change() is computed BEFORE the benchmark join;
  * the join with the benchmark is an inner join on the date index.

The risk filter and dashboard "Beta" field use the Blume-adjusted 3-year
weekly beta:  Blume = 0.33 + 0.67 * raw_weekly_beta, where raw_weekly_beta is
cov(weekly_ret_stock, weekly_ret_SPY) / var(weekly_ret_SPY) over the last
WEEKLY_BETA_WINDOW Friday closes. The trailing 12-month daily beta remains a
raw XGBoost feature only (features.py, column "beta").
"""

from __future__ import annotations

import logging
import math

import numpy as np
import pandas as pd

import config

log = logging.getLogger("stock_screener.betas")


# ---------------------------------------------------------------------------
# Alignment helpers
# ---------------------------------------------------------------------------
def aligned_closes(price_data: dict[str, pd.DataFrame],
                   tickers: list[str] | None = None) -> pd.DataFrame:
    """One DataFrame of adjusted closes, tz-naive, dates normalized to midnight."""
    want = list(dict.fromkeys((tickers or list(price_data)) + [config.BENCHMARK]))
    closes = pd.DataFrame({t: price_data[t]["close"] for t in want if t in price_data})
    closes.index = pd.DatetimeIndex(closes.index).tz_localize(None).normalize() \
        if closes.index.tz is not None else pd.DatetimeIndex(closes.index).normalize()
    closes = closes.dropna(how="all")
    closes = closes[~closes.index.duplicated(keep="last")].sort_index()
    return closes


def join_returns(closes: pd.DataFrame) -> pd.DataFrame:
    """Per-series pct_change computed BEFORE an inner join with the benchmark."""
    ret = closes.pct_change()
    if config.BENCHMARK not in ret:
        raise RuntimeError(f"Benchmark {config.BENCHMARK} missing from closes.")
    return ret.dropna(how="any")           # inner join: rows valid for bench AND stock


# ---------------------------------------------------------------------------
# Shifted-correlation diagnostics (Part 2)
# ---------------------------------------------------------------------------
def shifted_corrs(price_data: dict[str, pd.DataFrame],
                  tickers: list[str] | None = None) -> pd.DataFrame:
    """Same-day vs +/-1-day (shifted) correlation of the benchmark.

    Returns a DataFrame indexed by ticker with columns same_day, spy_minus_1
    (stock today vs SPY *previous* day), spy_plus_1 (stock today vs SPY *next*
    day). Correlation is Pearson over all daily observations.
    """
    closes = aligned_closes(price_data, tickers)
    ret = join_returns(closes)
    rb = ret[config.BENCHMARK]
    rows = {}
    for t in [t for t in ret.columns if t != config.BENCHMARK]:
        rs = ret[t]
        rows[t] = {
            "same_day": _corr(rs, rb),
            "spy_minus_1": _corr(rs, rb.shift(1)),
            "spy_plus_1": _corr(rs, rb.shift(-1)),
        }
    return pd.DataFrame.from_dict(rows, orient="index")


def _corr(a: pd.Series, b: pd.Series) -> float:
    df = pd.concat([a, b], axis=1, join="inner").replace([np.inf, -np.inf], np.nan).dropna()
    if len(df) < 3 or df.shape[1] != 2:
        return float("nan")
    return float(np.corrcoef(df.iloc[:, 0].to_numpy(dtype=float),
                             df.iloc[:, 1].to_numpy(dtype=float))[0, 1])


# ---------------------------------------------------------------------------
# Weekly (Friday-close) betas
# ---------------------------------------------------------------------------
def weekly_returns(price_data: dict[str, pd.DataFrame],
                   tickers: list[str] | None = None) -> pd.DataFrame:
    """Weekly Friday-close returns, inner-joined with the benchmark."""
    closes = aligned_closes(price_data, tickers)
    wk = closes.resample("W-FRI").last()
    return join_returns(wk)


def raw_weekly_beta(price_data: dict[str, pd.DataFrame],
                    tickers: list[str] | None = None) -> pd.Series:
    """Simple 3-year weekly beta = cov(stock, SPY) / var(SPY). NaN if < MIN_OBS."""
    wret = weekly_returns(price_data, tickers)
    rb = wret[config.BENCHMARK]
    out = {}
    for t in [t for t in wret.columns if t != config.BENCHMARK]:
        rs = wret[t]
        if rs.notna().sum() < config.WEEKLY_BETA_MIN_OBS:
            out[t] = np.nan
            continue
        cov = float(np.cov(rs, rb)[0, 1])
        var = float(np.var(rb, ddof=1))
        out[t] = cov / var if var > 1e-12 else np.nan
    return pd.Series(out, name="raw_weekly_beta").sort_index()


def blume_weekly_beta(price_data: dict[str, pd.DataFrame],
                      tickers: list[str] | None = None) -> pd.Series:
    """Blume-adjusted weekly beta (the dashboard / filter 'Beta' field)."""
    raw = raw_weekly_beta(price_data, tickers)
    blume = config.BLUME_ALPHA + (1.0 - config.BLUME_ALPHA) * raw
    blume.name = "blume_beta"
    return blume.sort_index()


# ---------------------------------------------------------------------------
# Per-ticker data quality scan (Part 2)
# ---------------------------------------------------------------------------
def scan_price_quality(price_data: dict[str, pd.DataFrame]) -> dict:
    """Flag suspicious daily price behavior:
      * single-day moves > 40%;
      * gaps > 5 business days with no trading;
      * runs of 5+ identical consecutive closes.
    Returns {"big_moves": [...], "gaps": [...], "identical_runs": [...]}.
    """
    big_moves, gaps, identical_runs = [], [], []
    for t, d in price_data.items():
        if t == config.BENCHMARK:
            continue
        close = pd.Series(d["close"]).sort_index()
        close.index = pd.DatetimeIndex(close.index).normalize()
        if close.empty:
            continue
        ret = close.pct_change()
        for ts, r in ret.items():
            if r is not None and (r := float(r)) is not None and abs(r) > 0.40:
                big_moves.append({"ticker": t, "date": str(ts.date()), "return": round(r, 4)})
        prev = close.index[0]
        for cur in close.index[1:]:
            missed = int(np.busday_count(prev.date(), cur.date()))
            if missed > 5:
                gaps.append({"ticker": t, "previous": str(prev.date()),
                             "next": str(cur.date()), "business_days_missed": missed - 1})
            prev = cur
        vals = close.to_numpy(dtype=float)
        run_start, run_len = 0, 1
        for i in range(1, len(vals) + 1):
            if i < len(vals) and vals[i] == vals[i - 1]:
                run_len += 1
            else:
                if run_len >= 5:
                    identical_runs.append({
                        "ticker": t,
                        "start": str(close.index[run_start].date()),
                        "end": str(close.index[i - 1].date()),
                        "consecutive_closes": run_len,
                    })
                run_start, run_len = i, 1
    return {"big_moves": big_moves, "gaps": gaps, "identical_runs": identical_runs}


# ---------------------------------------------------------------------------
# Diagnostics table (Part 2) : daily 252d beta, weekly beta, Blume, yfinance
# ---------------------------------------------------------------------------
def beta_diagnostics(price_data: dict[str, pd.DataFrame],
                     tickers: list[str] | None = None) -> pd.DataFrame:
    """15-ticker table comparing the different beta estimates."""
    tickers = tickers or list(config.DIAG_TICKERS)
    ret = join_returns(aligned_closes(price_data, tickers))
    rb = ret[config.BENCHMARK]
    daily_252, weekly, june_blume, yf_beta, obs = {}, {}, {}, {}, {}
    for t in tickers:
        if t not in ret:
            continue
        rs = ret[t][-252:]
        rbd = rb.tail(len(rs))
        var = float(np.var(rbd, ddof=1))
        daily_252[t] = float(np.cov(rs, rbd)[0, 1]) / var if var > 1e-12 else np.nan
        wr = weekly_returns(price_data, [t])[t]
        wrb = weekly_returns(price_data, [t])[config.BENCHMARK]
        obs[t] = int(wr.notna().sum())
        varw = float(np.var(wrb, ddof=1))
        raw = float(np.cov(wr, wrb)[0, 1]) / varw if varw > 1e-12 else np.nan
        weekly[t] = raw
        june_blume[t] = config.BLUME_ALPHA + (1.0 - config.BLUME_ALPHA) * raw
        yf_beta[t] = _yfinance_beta(t)
    out = pd.DataFrame({
        "daily_252_beta": daily_252,
        "weekly_3y_raw": weekly,
        "weekly_3y_blume": june_blume,
        "yfinance_beta": yf_beta,
        "weekly_obs": obs,
    })
    out.index.name = "ticker"
    return out


def _yfinance_beta(ticker: str) -> float | None:
    import yfinance as yf
    try:
        b = yf.Ticker(ticker).info.get("beta")
        return round(float(b), 3) if b is not None else None
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Universe-wide summary (persisted for verify.py)
# ---------------------------------------------------------------------------
def build_beta_summary(price_data: dict[str, pd.DataFrame],
                       tickers: list[str],
                       sector_map: dict[str, str]) -> dict:
    """ticker -> {blume_beta, raw_weekly_beta, weekly_obs, sector, flagged}.
    flagged = insufficient weekly history OR blume beta outside the sanity band."""
    blume = blume_weekly_beta(price_data, tickers)
    raw = raw_weekly_beta(price_data, tickers)
    wret = weekly_returns(price_data, tickers)
    obs = wret.notna().sum() if not wret.empty else pd.Series(dtype=int)
    out = {}
    for t in tickers:
        lo, hi = config.BLUME_BETA_RANGE
        b = blume.get(t)
        b = None if b is None or (isinstance(b, float) and (math.isnan(b) or math.isinf(b))) else float(b)
        r = raw.get(t)
        r = None if r is None or (isinstance(r, float) and (math.isnan(r) or math.isinf(r))) else float(r)
        nobs = int(obs.get(t, 0)) if isinstance(obs.get(t, 0), (int, float)) and obs.get(t, 0) == obs.get(t, 0) else 0
        flagged = (b is None) or not (lo <= b <= hi)
        out[t] = {
            "blume_beta": round(b, 4) if b is not None else None,
            "raw_weekly_beta": round(r, 4) if r is not None else None,
            "weekly_obs": nobs,
            "sector": sector_map.get(t),
            "flagged": bool(flagged),
        }
    return {"as_of": None, "constants": {
        "blume_alpha": config.BLUME_ALPHA,
        "window_weeks": config.WEEKLY_BETA_WINDOW,
        "min_obs": config.WEEKLY_BETA_MIN_OBS,
        "sanity_range": list(config.BLUME_BETA_RANGE),
    }, "tickers": out}
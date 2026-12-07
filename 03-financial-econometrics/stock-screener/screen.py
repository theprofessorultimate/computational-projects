"""Risk-aware screening: hard filters, quality screen, weights, ratings."""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

import config
from data import fundamental_text, fundamental_value

log = logging.getLogger("stock_screener.screen")


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------
def screen(datasets, model, fundas: pd.DataFrame):
    """Score the latest cross-section and build the full result table.

    Returns (frame, flags, relax_info): frame has one row per universe ticker
    using the exact Airtable field names; flags maps ticker -> list of quality
    notes; relax_info describes any hard-filter relaxation that was applied.

    The risk filter uses the Blume-adjusted 3-year weekly beta, which main.py
    attaches to datasets.raw as column 'blume_beta' (betas.blume_weekly_beta).
    """
    from features import prediction_frame

    live = datasets.live
    raw = datasets.raw
    preds = prediction_frame(model, live)

    score_pct = preds.rank(pct=True) * 100.0   # percentile 0-100 across universe
    score_rank = preds.rank(ascending=False, method="min").astype(int)

    rows = {}
    for ticker in config.TICKERS:
        has_pred = ticker in score_pct.index
        rows[ticker] = {
            "Company Name": fundamental_text(fundas, ticker, "long_name") or ticker,
            "Sector": fundamental_text(fundas, ticker, "sector"),
            "Rating": None,
            "Model Score": (round(float(score_pct[ticker]), 1) if has_pred else None),
            "Score Rank": (int(score_rank[ticker]) if has_pred else None),
            "Suggested Weight %": None,
            "Filter Reason": None,
            "Passed": False,
        }

    frame = pd.DataFrame.from_dict(rows, orient="index")
    frame.index.name = "ticker"
    frame["Ticker"] = frame.index  # dashboard-friendly primary field

    attach_dashboard_fields(frame, raw, fundas)
    relax_info = _apply_hard_filters(frame, raw, fundas, live)
    assign_ratings(frame)

    flags = quality_flags(frame, fundas)
    log_summary(frame, datasets.as_of, flags, relax_info)
    return frame, flags, relax_info


# ---------------------------------------------------------------------------
# Hard risk filters (Part 3) with two-step relaxation
# ---------------------------------------------------------------------------
def _apply_hard_filters(frame: pd.DataFrame, raw: pd.DataFrame, fundas: pd.DataFrame,
                        live: pd.DataFrame) -> list[str]:
    """Apply the Part 3 hard filters; if fewer than MIN_PASSING pass, relax first
    volatility (-> 35%), then max drawdown (-> -35%), each time re-evaluating.

    Returns a list of human-readable relaxation notes for the log.
    """
    vol_cap, dd_cap = config.MAX_VOL_12M, config.MIN_MAX_DRAWDOWN
    relax_info: list[str] = []

    reasons = {t: _hard_filter_reason(t, raw, fundas, live, vol_cap, dd_cap)
               for t in frame.index}
    n_pass = sum(1 for r in reasons.values() if r is None)

    if n_pass < config.MIN_PASSING and vol_cap < config.MAX_VOL_12M_RELAXED - 1e-9:
        vol_cap = config.MAX_VOL_12M_RELAXED
        reasons = {t: _hard_filter_reason(t, raw, fundas, live, vol_cap, dd_cap)
                   for t in frame.index}
        n_pass = sum(1 for r in reasons.values() if r is None)
        relax_info.append(f"Only {n_pass} names passed the strict screen; "
                          f"volatility cap relaxed to {vol_cap*100:.0f}% for this run.")
    if n_pass < config.MIN_PASSING and dd_cap > config.MIN_MAX_DRAWDOWN_RELAXED + 1e-9:
        dd_cap = config.MIN_MAX_DRAWDOWN_RELAXED
        reasons = {t: _hard_filter_reason(t, raw, fundas, live, vol_cap, dd_cap)
                   for t in frame.index}
        relax_info.append(f"Still only {sum(1 for r in reasons.values() if r is None)} "
                          f"names passing; max-drawdown floor relaxed to "
                          f"{dd_cap*100:.0f}% for this run.")
    if not relax_info:
        relax_info.append(f"All {n_pass} passing names met the strict screen "
                          f"(Blume beta <= {config.MAX_BLUME_BETA:.2f}, vol <= "
                          f"{vol_cap*100:.0f}%, drawdown >= {dd_cap*100:.0f}%).")
    log.info("Hard filters: %d of %d tickers pass (Blume beta <= %.2f)", n_pass,
             len(frame), config.MAX_BLUME_BETA)

    for ticker, reason in reasons.items():
        frame.loc[ticker, "Filter Reason"] = reason or None
        frame.loc[ticker, "Passed"] = reason is None
    frame.attrs["screen_caps"] = {"vol_cap": float(vol_cap), "max_dd_cap": float(dd_cap)}
    return relax_info


def _hard_filter_reason(ticker: str, raw: pd.DataFrame, fundas: pd.DataFrame,
                        live: pd.DataFrame, vol_cap: float, dd_cap: float) -> str | None:
    if ticker not in live.index.get_level_values("ticker"):
        return "Insufficient price history for risk metrics"
    blume = _num(raw, ticker, "blume_beta")
    vol = _num(raw, ticker, "vol_12m")
    mdd = _num(raw, ticker, "max_dd")
    margin = fundamental_value(fundas, ticker, "profit_margin")

    if blume is None or vol is None or mdd is None:
        return "Insufficient price history for risk metrics"

    reasons = []
    if blume > config.MAX_BLUME_BETA:
        reasons.append(f"3Y weekly Blume beta above {config.MAX_BLUME_BETA:.2f}")
    if vol > vol_cap:
        reasons.append(f"12M volatility above {vol_cap * 100:.0f}%")
    if mdd < dd_cap:
        reasons.append(f"12M max drawdown below {dd_cap * 100:.0f}%")
    cap = fundamental_value(fundas, ticker, "market_cap")
    if cap is not None and cap < config.MIN_MARKET_CAP:
        reasons.append("Market cap below $10B")
    if margin is not None and margin < 0:
        reasons.append("Negative profit margin")
    return "; ".join(reasons) if reasons else None


def quality_flags(frame: pd.DataFrame, fundas: pd.DataFrame) -> dict[str, list[str]]:
    """Non-excluding notes surfaced only in the terminal log.

    The debt/equity note is NOT a quality concern: for firms with tiny or
    negative book equity (or aggressive buybacks) D/E is distorted, so it is
    only surfaced when book equity is positive and meaningful, and it is
    relabeled accordingly.
    """
    flags: dict[str, list[str]] = {}
    for ticker in frame.index:
        notes = []
        debt = fundamental_value(fundas, ticker, "debt_to_equity")
        mcap = fundamental_value(fundas, ticker, "market_cap")
        ptb = fundamental_value(fundas, ticker, "price_to_book")
        book_equity = (mcap / ptb) if (ptb and ptb > 0 and mcap) else None
        if (debt is not None and debt > config.DEBT_EQUITY_FLAG
                and book_equity is not None and book_equity > 1_000_000_000):
            notes.append(f"High leverage, D/E {debt:.0f} (D/E may be distorted by buybacks)")
        missing = [k for k in ("market_cap", "roe", "profit_margin", "revenue_growth")
                   if fundamental_value(fundas, ticker, k) is None]
        if missing:
            notes.append("Missing fundamentals: " + ", ".join(missing))
        if notes:
            flags[ticker] = notes
    return flags


# ---------------------------------------------------------------------------
# Ratings & weights
# ---------------------------------------------------------------------------
def assign_ratings(frame: pd.DataFrame) -> None:
    passed = frame["Passed"].astype(bool)
    ranked = passed & frame["Model Score"].notna()
    order = frame.loc[ranked].sort_values("Model Score", ascending=False).index
    for i, ticker in enumerate(order):
        if i < config.STRONG_BUY_N:
            rating = "Strong Buy"
        elif i < config.TOP_N:
            rating = "Buy"
        else:
            rating = "Neutral"
        frame.loc[ticker, "Rating"] = rating
    frame.loc[~passed, "Rating"] = "Filtered Out"
    frame["Selected"] = frame["Rating"].isin(["Strong Buy", "Buy"])


def assign_weights(frame: pd.DataFrame, weights: dict[str, float] | None = None) -> None:
    """Set 'Suggested Weight %' from the LP portfolio solution (ported in main)."""
    frame["Suggested Weight %"] = 0.0
    if not weights:
        return
    for ticker, w in weights.items():
        if ticker in frame.index:
            frame.loc[ticker, "Suggested Weight %"] = round(w * 100.0, 1)


# ---------------------------------------------------------------------------
# Dashboard fields
# ---------------------------------------------------------------------------
def attach_dashboard_fields(frame: pd.DataFrame, raw: pd.DataFrame, fundas: pd.DataFrame) -> None:
    frame["Price"] = frame.index.map(lambda t: _num(raw, t, "close"))
    frame["Beta"] = frame.index.map(lambda t: _num(raw, t, "blume_beta"))
    frame["vol_12m"] = frame.index.map(lambda t: _num(raw, t, "vol_12m"))
    frame["Volatility %"] = frame.index.map(lambda t: _pct(raw, t, "vol_12m"))
    frame["Max Drawdown %"] = frame.index.map(lambda t: _pct(raw, t, "max_dd"))
    frame["3M Return %"] = frame.index.map(lambda t: _pct(raw, t, "ret_3m"))
    frame["12M Return %"] = frame.index.map(lambda t: _pct(raw, t, "ret_12m"))

    funda_cols = {
        "Market Cap ($B)": ("market_cap", lambda v: round(v / 1e9, 1)),
        "Trailing P/E": ("trailing_pe", lambda v: round(v, 1)),
        "Forward P/E": ("forward_pe", lambda v: round(v, 1)),
        "Price/Book": ("price_to_book", lambda v: round(v, 1)),
        "Dividend Yield %": ("dividend_yield", lambda v: round(v, 1)),
        "ROE %": ("roe", lambda v: round(v, 1)),
        "Profit Margin %": ("profit_margin", lambda v: round(v, 1)),
        "Revenue Growth %": ("revenue_growth", lambda v: round(v, 1)),
        "Debt/Equity": ("debt_to_equity", lambda v: round(v, 1)),
    }
    for field, (key, fmt) in funda_cols.items():
        frame[field] = frame.index.map(lambda t, k=key, f=fmt: _nf(fundamental_value(fundas, t, k), f))


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _num(source, ticker: str, col: str):
    try:
        v = source.loc[ticker, col]
    except (KeyError, IndexError, TypeError):
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    if np.isnan(f) or np.isinf(f):
        return None
    return f


def _pct(raw: pd.DataFrame, ticker: str, col: str):
    v = _num(raw, ticker, col)
    return round(v * 100.0, 1) if v is not None else None


def _nf(value, fmt):
    return fmt(value) if value is not None else None


# ---------------------------------------------------------------------------
# Terminal summary
# ---------------------------------------------------------------------------
def log_summary(frame: pd.DataFrame, as_of: pd.Timestamp, flags: dict[str, list[str]],
                relax_info: list[str] | None = None) -> None:
    top = frame[frame["Selected"]].sort_values("Model Score", ascending=False).head(config.TOP_N)
    log.info("Screened %d tickers as of %s; %d pass risk filters; %d selected.",
             len(frame), as_of.date(), int(frame["Passed"].sum()), len(top))
    for note in (relax_info or []):
        log.info("  Screen relaxation: %s", note)
    log.info("Weighting: %s", config.WEIGHT_METHOD_DESCRIPTION)
    for ticker in frame.loc[~frame["Passed"], "Filter Reason"].dropna().items():
        log.info("  Filtered out: %-6s %s", ticker[0], ticker[1])
    for ticker, notes in flags.items():
        log.info("  Note:         %-6s %s", ticker, " | ".join(notes))
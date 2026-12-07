"""Download, cache, and snapshot data (prices + fundamentals) via yfinance.

Prices are cached as long-form Parquet and only re-downloaded when stale.
Fundamentals are a current snapshot (NOT point-in-time) and are cached per
TTL. Never use fundamentals as model features - see features.py.
"""

from __future__ import annotations

import logging
import time
from datetime import datetime, timezone

import pandas as pd

import config

log = logging.getLogger("stock_screener.data")

PRICE_COLUMNS = ["close", "volume"]
ACTIVE_UNIVERSE_FILE = config.CACHE_DIR / "active_universe.parquet"
SKIPPED_UNIVERSE_FILE = config.CACHE_DIR / "skipped_universe.parquet"


def active_tickers() -> list[str]:
    """Tickers that actually have cached price data (the achievable universe).

    Fallback: the configured universe. Kept in sync with the price cache so a
    temporarily-failed ticker does not force a re-download every run.
    """
    try:
        if ACTIVE_UNIVERSE_FILE.exists():
            syms = pd.read_parquet(ACTIVE_UNIVERSE_FILE)["symbol"].tolist()
            if syms:
                return syms
    except Exception:
        pass
    return list(config.TICKERS)


def _save_skipped(attempted: list[str], got: set[str]) -> None:
    """Record tickers we tried but could not fetch, with a timestamp so they
    are retried at most once per UNIVERSE_TTL instead of every run."""
    try:
        recent: dict[str, pd.Timestamp] = {}
        if SKIPPED_UNIVERSE_FILE.exists():
            df = pd.read_parquet(SKIPPED_UNIVERSE_FILE)
            recent = dict(zip(df["symbol"], pd.to_datetime(df["at"])))
        now = pd.Timestamp.now()
        for t in attempted:
            if t not in got:
                recent[t] = now  # (re)mark as failed now
            else:
                recent.pop(t, None)
        recent = {t: at for t, at in recent.items()
                  if (now - at) < config.UNIVERSE_TTL * 3}  # forget very old
        pd.DataFrame({"symbol": list(recent), "at": list(recent.values())}).to_parquet(
            SKIPPED_UNIVERSE_FILE, index=False)
    except Exception:
        pass


def _skipped_recently() -> set[str]:
    try:
        if not SKIPPED_UNIVERSE_FILE.exists():
            return set()
        df = pd.read_parquet(SKIPPED_UNIVERSE_FILE)
        now = pd.Timestamp.now()
        recent = pd.to_datetime(df["at"])
        recent = recent[(now - recent) < config.UNIVERSE_TTL]
        return set(df.loc[recent.index, "symbol"])
    except Exception:
        return set()


# ---------------------------------------------------------------------------
# Prices
# ---------------------------------------------------------------------------
def _cache_filename(kind: str) -> str:
    return str(config.CACHE_DIR / f"{kind}.parquet")


def _download_window(tickers: list[str], start: str) -> dict[str, pd.DataFrame]:
    """Download daily adjusted OHLCV for a list of tickers from `start`.

    Returns {ticker: DataFrame[close, volume]} skipping failed tickers.
    """
    import yfinance as yf

    if not tickers:
        return {}
    data: dict[str, pd.DataFrame] = {}
    try:
        frame = yf.download(
            tickers,
            start=start,
            end=None,
            interval="1d",
            auto_adjust=True,
            group_by="ticker",
            threads=True,
            progress=False,
            timeout=30,
        )
    except Exception as exc:  # yfinance is flaky; give a clear log line
        log.error("Download failed for batch %s: %s", tickers, exc)
        return data

    if frame is None or frame.empty:
        log.warning("Download returned no data for %s", tickers)
        return data

    # yf.download returns MultiIndex columns (Ticker, Price) with group_by.
    names = frame.columns.get_level_values(0).unique() if isinstance(
        frame.columns, pd.MultiIndex
    ) else frame.columns
    for ticker in names:
        col = frame[ticker] if isinstance(frame.columns, pd.MultiIndex) else frame
        t = str(ticker)
        if "Close" not in col.columns:
            continue
        sub = col[["Close", "Volume"]].copy()
        sub.columns = PRICE_COLUMNS
        sub.index.name = "date"
        sub = sub.replace([float("inf"), -float("inf")], float("nan"))
        sub = sub.dropna(subset=["close"])
        sub["close"] = pd.to_numeric(sub["close"], errors="coerce")
        sub["volume"] = pd.to_numeric(sub["volume"], errors="coerce")
        sub = sub.loc[sub["close"] > 0]
        if sub.empty:
            log.warning("Skipping %s: no usable price data", ticker)
            continue
        # Skip tickers with fewer than ~5 years of history (universe rule).
        if len(sub) < config.UNIVERSE_MIN_HISTORY or (
            len(sub) and (sub.index.max() - sub.index.min()).days < 5 * 365 - 30
        ):
            log.warning("Skipping %s: %.1f y of data (< 5y required)",
                        ticker, (len(sub) / 245.0))
            continue
        data[t] = sub[PRICE_COLUMNS]
    return data


def get_prices(force: bool = False) -> dict[str, pd.DataFrame]:
    """Return {ticker: DataFrame[close, volume]}, cached in Parquet.

    Only tickers missing from (or stale in) the cache are re-downloaded, each
    over the FULL 8-year window so adjusted prices from overlapping download
    boundaries never mix (avoids seams). `force` re-downloads everything.
    """
    config.CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache = _cache_filename("prices")
    cached = _load_price_cache(cache)
    have = set(cached["ticker"].unique()) if not cached.empty else set()

    if force:
        # Explicit re-download: try every configured ticker + benchmark.
        want = list(dict.fromkeys(config.TICKERS + [config.BENCHMARK]))
    else:
        # Routine run: configured universe minus tickers that failed recently.
        want = [t for t in config.TICKERS if t not in _skipped_recently()] + [config.BENCHMARK]
    missing = [t for t in want if t not in have]

    if not force and not missing and _cache_fresh(cached) and _cache_covers_universe(cached):
        log.info("Price cache is fresh (%s): using cached data", cached["date"].max())
        return _split_long_prices(cached)

    now = pd.Timestamp.now().normalize()
    start = (now - pd.DateOffset(years=config.HISTORY_YEARS) - pd.Timedelta(days=7)).strftime("%Y-%m-%d")
    if missing:
        log.info("Downloading %d missing tickers of daily history since %s ...", len(missing), start)
        fresh = _download_window(missing, start)
        frames = _split_long_prices(cached) if not cached.empty else {}
        frames = {t: d for t, d in frames.items() if t not in fresh}  # replace, full window
        frames.update(fresh)
        _save_skipped(missing, set(fresh.keys()))
    else:
        log.info("Downloading %d tickers of daily history since %s ...", len(want), start)
        fresh = _download_window(want, start)
        frames = fresh

    if config.BENCHMARK not in frames:
        raise RuntimeError(f"Benchmark {config.BENCHMARK} could not be downloaded; cannot build features.")

    long = _long_prices(frames)
    long.to_parquet(cache, index=False)
    # Persist the achievable universe so downstream code (fundamentals, screen)
    # operate on exactly the tickers we actually have.
    active = sorted(t for t in frames if t != config.BENCHMARK)
    pd.DataFrame({"symbol": active}).to_parquet(ACTIVE_UNIVERSE_FILE)
    log.info("Cached %d rows (%d tickers) to %s", len(long), long["ticker"].nunique(), cache)
    return frames


def _load_price_cache(path: str) -> pd.DataFrame:
    import os

    if not os.path.exists(path):
        return pd.DataFrame()
    try:
        df = pd.read_parquet(path)
        df["date"] = pd.to_datetime(df["date"])
        return df
    except Exception as exc:  # corrupt cache: treat as empty
        log.warning("Could not read price cache (%s); ignoring it", exc)
        return pd.DataFrame()


def _long_prices(data: dict[str, pd.DataFrame]) -> pd.DataFrame:
    if not data:
        return pd.DataFrame(columns=["ticker", "date", *PRICE_COLUMNS])
    frames = [d.copy().reset_index().assign(ticker=t) for t, d in data.items()]
    return pd.concat(frames, ignore_index=True)[["ticker", "date", *PRICE_COLUMNS]]


def _split_long_prices(long: pd.DataFrame) -> dict[str, pd.DataFrame]:
    out: dict[str, pd.DataFrame] = {}
    for ticker, grp in long.groupby("ticker"):
        sub = grp.sort_values("date").set_index("date")[PRICE_COLUMNS]
        out[str(ticker)] = sub
    return out


def _cache_fresh(long: pd.DataFrame) -> bool:
    if long.empty:
        return False
    if "date" not in long.columns or long["date"].isna().all():
        return False
    last = pd.to_datetime(long["date"]).max()
    cutoff = pd.Timestamp.now().normalize() - pd.Timedelta(days=config.CACHE_FRESHNESS_DAYS)
    return last >= cutoff


def _cache_covers_universe(long: pd.DataFrame) -> bool:
    """Cache is usable only if every achievable ticker (minus failures) is present."""
    if long.empty or "ticker" not in long.columns:
        return False
    have = set(long["ticker"].unique()) - {config.BENCHMARK}
    try:
        want = set(pd.read_parquet(ACTIVE_UNIVERSE_FILE)["symbol"].tolist())
    except Exception:
        want = set(config.TICKERS)
    return have == want


# ---------------------------------------------------------------------------
# Fundamentals snapshot (NOT point-in-time - do not use as model features)
# ---------------------------------------------------------------------------
FUNDA_SOURCES = {
    "trailing_pe": "trailingPE",
    "forward_pe": "forwardPE",
    "price_to_book": "priceToBook",
    "market_cap": "marketCap",
    "dividend_yield": "dividendYield",
    "roe": "returnOnEquity",
    "profit_margin": "profitMargins",
    "revenue_growth": "revenueGrowth",
    "debt_to_equity": "debtToEquity",
    "sector": "sector",
}
FUNDA_FIELDS = list(FUNDA_SOURCES) + ["long_name", "fetched_at"]


def _clean_fraction(value):
    """Convert a yfinance fraction/percent to a Python percent number, or None."""
    nan = float("nan")
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    if pd.isna(v) or v == nan:
        return None
    if abs(v) <= 3:  # fraction -> percent
        return round(v * 100.0, 2)
    return round(v, 2)


def _clean_yield(value):
    """yfinance >=1.7 returns dividend yield in percent; older in fraction."""
    nan = float("nan")
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    if pd.isna(v) or v == nan:
        return None
    if 0 < v < 0.01:  # fraction form
        return round(v * 100.0, 2)
    return round(v, 2)


def _fetch_fundamentals(tickers: list[str]) -> dict[str, dict]:
    """One-time fetch of the fundamentals snapshot for each ticker."""
    import yfinance as yf

    out: dict[str, dict] = {}
    for i, ticker in enumerate(tickers, 1):
        row: dict = {}
        try:
            info = yf.Ticker(ticker).get_info()
            for key, src in FUNDA_SOURCES.items():
                raw = info.get(src)
                row[key] = _clean_fraction(raw) if key != "dividend_yield" else _clean_yield(raw)
                if key == "market_cap" and raw is not None:
                    row[key] = float(raw)
            name = info.get("longName") or info.get("shortName")
            row["long_name"] = str(name) if name else ticker
            row["sector"] = str(info.get("sector")) if info.get("sector") else None
            log.info("  [%2d/%d] %s fundamentals ok", i, len(tickers), ticker)
        except Exception as exc:
            log.warning("  [%2d/%d] %s fundamentals failed: %s", i, len(tickers), ticker, exc)
            row = {k: None for k in FUNDA_FIELDS}
            row["long_name"] = ticker
        row["fetched_at"] = pd.Timestamp(datetime.now(timezone.utc))
        out[ticker] = row
        time.sleep(0.15)  # be gentle with Yahoo's rate limits
    return out


def get_fundamentals() -> pd.DataFrame:
    """Current fundamentals snapshot per ticker, cached for a few hours.

    Returns a DataFrame indexed by ticker with FUNDA_FIELDS columns.
    Missing values are NaN and are handled as nulls downstream.
    """
    config.CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache = _cache_filename("fundamentals")
    try:
        cached = pd.read_parquet(cache)
        cached = cached[cached.index.isin(config.TICKERS)]
    except Exception:
        cached = pd.DataFrame(columns=FUNDA_FIELDS)

    ttl = pd.Timedelta(hours=config.CACHE_FUNDAMENTALS_HOURS)
    need = []
    for ticker in config.TICKERS:
        if ticker not in cached.index or _stale(cached.loc[ticker, "fetched_at"], ttl):
            need.append(ticker)

    if need:
        log.info("Fetching fundamentals snapshot for %d tickers (cached data older than %sh)...",
                 len(need), config.CACHE_FUNDAMENTALS_HOURS)
        fresh = _fetch_fundamentals(sorted(need))
        frame = pd.DataFrame(fresh).T.reindex(columns=FUNDA_FIELDS)
        cache_df = cached.combine_first(frame) if not cached.empty else frame
        cache_df = cache_df.loc[cache_df.index.isin(config.TICKERS)]
        cache_df.to_parquet(cache)
    else:
        cache_df = cached
        log.info("Fundamentals snapshot is fresh; using cached data")

    return cache_df


def _stale(fetched, ttl: pd.Timedelta) -> bool:
    if not isinstance(fetched, pd.Timestamp):
        return True
    age = pd.Timestamp.now(tz=None) - fetched.to_pydatetime().replace(tzinfo=None)
    return age > ttl


def fundamental_value(fundas: pd.DataFrame, ticker: str, field: str):
    try:
        value = fundas.loc[ticker, field]
    except Exception:
        return None
    if isinstance(value, pd.Series):
        value = value.iloc[0]
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    if pd.isna(f):
        return None
    return f


def fundamental_text(fundas: pd.DataFrame, ticker: str, field: str) -> str | None:
    try:
        value = fundas.loc[ticker, field]
    except Exception:
        return None
    if isinstance(value, pd.Series):
        value = value.iloc[0]
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    text = str(value).strip()
    return text or None
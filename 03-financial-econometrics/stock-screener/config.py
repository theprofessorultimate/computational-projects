"""Central configuration for the stock screener.

Edit this file to change the universe of tickers or the risk thresholds.
"""

from pathlib import Path

import pandas as pd

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent
CACHE_DIR = PROJECT_ROOT / "data" / "cache"
OUTPUT_DIR = PROJECT_ROOT / "output"
MODEL_DIR = PROJECT_ROOT / "models"

# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
HISTORY_YEARS = 8  # years of daily history to download
BENCHMARK = "SPY"  # market benchmark for beta and excess returns
CACHE_FRESHNESS_DAYS = 4  # re-download only if cached data is older than this
CACHE_FUNDAMENTALS_HOURS = 12  # fundamentals snapshot TTL

# ---------------------------------------------------------------------------
# Universe: ~200-300 large-cap US stocks across all 11 GICS sectors.
# Active tickers come from the current S&P 500 constituents when fetchable,
# otherwise a hardcoded large-cap fallback. SPY is added automatically as
# the benchmark. See also data.cache.universe.parquet (refreshed daily).
# ---------------------------------------------------------------------------
UNIVERSE_URL = "https://raw.githubusercontent.com/datasets/s-and-p-500-companies/master/data/constituents.csv"
UNIVERSE_FILE = PROJECT_ROOT / "data" / "cache" / "universe.parquet"
UNIVERSE_MAX = 280          # cap so downloads / tuning stay fast
UNIVERSE_MIN_HISTORY = 5 * 245  # skip tickers with < 5 years of daily data
UNIVERSE_TTL = pd.Timedelta(days=1)


def read_sp500_table() -> pd.DataFrame | None:
    """Fetch current S&P 500 constituents (Symbol, GICS Sector, ...). None on failure."""
    import io
    import ssl

    import certifi
    import urllib.request

    ctx = ssl.create_default_context(cafile=certifi.where())
    req = urllib.request.Request(
        UNIVERSE_URL, headers={"User-Agent": "Mozilla/5.0 (research script)"}
    )
    try:
        with urllib.request.urlopen(req, timeout=25, context=ctx) as r:
            raw = r.read()
        df = pd.read_csv(io.BytesIO(raw))
        if df.empty:
            return None
        df["Symbol"] = df["Symbol"].astype(str).str.strip().str.upper().str.replace(".", "-", regex=False)
        return df
    except Exception:
        return None


def _sector_balanced(df: pd.DataFrame, cap: int = UNIVERSE_MAX) -> list[str]:
    """Trim current constituents to ~`cap` while keeping every GICS sector.

    Sectors are weighted proportionally; within each sector the pick is
    alphabetical (deterministic and arbitrary, so it biases neither toward
    any return factor nor toward recent performance).
    """
    syms = list(dict.fromkeys(df["Symbol"].tolist()))
    if not syms:
        return []
    if len(syms) <= cap:
        return syms
    by_sector: dict = {}
    for s, sec in zip(df["Symbol"], df["GICS Sector"].fillna("Unknown")):
        by_sector.setdefault(sec, []).append(s)
    n = len(syms)
    budget = {sec: max(5, int(cap * len(items) / n)) for sec, items in by_sector.items()}
    chosen: list[str] = []
    for sec, items in by_sector.items():
        chosen.extend(sorted(items)[: budget[sec]])
    for s in sorted(set(syms) - set(chosen)):
        if len(chosen) >= cap:
            break
        chosen.append(s)
    return chosen[:cap]


FALLBACK_TICKERS = [
    # Information Technology
    "AAPL", "MSFT", "AVGO", "ORCL", "CRM", "ACN", "AMD", "INTC", "CSCO", "IBM",
    "QCOM", "TXN", "AMAT", "LRCX", "MU", "ADBE", "NOW", "ADP", "INTU", "ANET",
    "PANW", "CRWD", "FTNT", "DELL", "SMCI", "SNOW", "PLTR", "HPQ", "NTAP", "STX",
    "APH", "CDNS", "SNPS", "KLAC", "ADI", "MCHP", "NXPI", "ZM", "WDAY",
    "TEAM", "DDOG", "HPE", "ANSS", "TYL", "VRSN", "FICO", "JBL", "SWKS", "QRVO",
    # Health Care
    "UNH", "JNJ", "LLY", "ABBV", "MRK", "PFE", "TMO", "ABT", "DHR", "BMY",
    "AMGN", "GILD", "VRTX", "ISRG", "MDT", "SYK", "BSX", "REGN", "CVS", "CI",
    "HUM", "ELV", "MCK", "CAH", "COR", "IQV", "ILMN", "HCA", "EW", "BDX",
    "ZTS", "MRNA", "IDXX", "BAX", "DXCM", "HOLX", "WST", "LH", "DGX", "STE",
    "PODD", "GEHC", "RMD", "TFX", "COO", "ALGN", "CNC",
    # Financials
    "BRK-B", "JPM", "BAC", "WFC", "C", "GS", "MS", "SCHW", "BLK", "AXP",
    "V", "MA", "PYPL", "COF", "DFS", "FITB", "HBAN", "KEY", "PNC", "TFC",
    "USB", "MTB", "CMA", "RF", "STT", "NTRS", "BEN", "AMP", "TROW", "MCO",
    "MSCI", "ICE", "NDAQ", "CME", "SPGI", "BK", "FDS", "AFL", "MET",
    "PRU", "ALL", "TRV", "CB", "AIG", "PGR",
    # Consumer Discretionary
    "AMZN", "HD", "MCD", "NKE", "TSLA", "SBUX", "LOW", "TJX", "ROST", "TGT",
    "BBY", "DG", "DLTR", "YUM", "CMG", "DPZ", "BKNG", "MAR", "HLT", "EXPE",
    "ABNB", "UBER",
    # Communication Services
    "GOOGL", "META", "NFLX", "DIS", "VZ", "T", "TMUS", "CMCSA", "CHTR", "WBD",
    "EA", "TTWO", "WYNN", "MGM", "OMC", "IPG", "NYT",
    # Industrials
    "CAT", "GE", "HON", "UNP", "RTX", "BA", "LMT", "GD", "NOC", "PH",
    "ETN", "EMR", "ROP", "CSX", "NSC", "FDX", "UPS", "UAL", "DAL", "LUV",
    "CTAS", "FAST", "GWW", "ITW", "MMM", "PWR", "PAYX",
    "TDG", "EFX", "TT", "IR", "AME", "WAB", "GPN",
    # Consumer Staples
    "WMT", "PG", "KO", "PEP", "COST", "PM", "MO", "CL", "KMB", "SJM",
    "GIS", "K", "CAG", "CPB", "HRL", "TAP", "STZ", "MNST", "KDP", "CHD",
    "MDLZ", "KR", "TSN", "LW", "MKC", "HSY", "SYY",
    # Energy
    "XOM", "CVX", "COP", "SLB", "EOG", "KMI", "WMB", "OKE", "MPC", "PSX",
    "VLO", "HES", "FANG", "DVN", "CTRA", "MRO", "OXY", "HAL", "BKR", "RRC",
    # Utilities
    "NEE", "DUK", "SO", "D", "AEP", "EXC", "ED", "EIX", "ETR", "PEG",
    "PPL", "CMS", "CNP", "AEE", "FE", "ES", "NI", "ATO", "AWK", "SRE",
    "WEC", "XEL", "LNT", "AES", "PNW", "EVRG", "IDA", "NJR", "OGE", "UGI",
    # Materials
    "LIN", "SHW", "APD", "FCX", "NEM", "CLF", "STLD", "NUE", "VMC", "MLM",
    "ECL", "PPG", "DD", "ALB", "FMC", "CE", "EMN", "IFF", "LYB", "DOW",
    "AVY", "AMCR", "PKG", "SEE", "CF", "MOS",
    # Real Estate
    "PLD", "AMT", "SPG", "O", "EQIX", "DLR", "PSA", "WELL", "AVB", "EQR",
    "MAA", "ESS", "ARE", "VTR", "CCI", "SBAC", "IRM", "WY", "ELS", "HST",
    "VICI", "GLPI", "WPC", "EXR", "CPT", "BXP", "KIM", "FRT", "REG", "UDR",
]


def _fallback_universe() -> list[str]:
    seen: list[str] = []
    for s in FALLBACK_TICKERS:
        s = s.strip().upper().replace(".", "-")
        if s and s not in seen:
            seen.append(s)
    return seen


def load_tickers(force: bool = False) -> list[str]:
    """Active universe: cached -> web S&P 500 -> hardcoded fallback.

    Cached to data/cache/universe.parquet for one day so every module sees the
    same list without re-fetching.
    """
    import os

    if not force and os.path.exists(UNIVERSE_FILE):
        try:
            syms = pd.read_parquet(UNIVERSE_FILE)["symbol"].tolist()
            if syms and len(syms) >= 150:
                return syms
        except Exception:
            pass

    df = read_sp500_table()
    if df is not None and len(df) >= 150:
        syms = _sector_balanced(df)
    else:
        syms = _fallback_universe()
    if not syms:
        raise RuntimeError("Could not determine the stock universe.")
    data_dir = PROJECT_ROOT / "data" / "cache"
    data_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"symbol": syms}).to_parquet(UNIVERSE_FILE)
    return syms


TICKERS = load_tickers()

# ---------------------------------------------------------------------------
# Features (price-only; see features.py for exact definitions)
# ---------------------------------------------------------------------------
FEATURES = [
    "ret_1m",      # 1-month return
    "rev_1m",      # 1-month reversal (negative of ret_1m)
    "ret_3m",      # 3-month return
    "ret_6m",      # 6-month return
    "mom_6_1",     # 6-1 month momentum (fade the most recent month)
    "ret_12m",     # 12-month return, skipping the most recent month
    "vol_3m",      # 3-month annualized volatility
    "vol_12m",     # 12-month annualized volatility
    "dvol_12m",    # 12-month downside volatility (std of negative daily returns)
    "skew_6m",     # 6-month return skewness
    "max1d_3m",    # maximum single-day return over 3 months
    "beta",        # 12-month rolling beta vs SPY
    "resid_vol",   # 12-month residual volatility vs SPY
    "max_dd",      # 12-month maximum drawdown
    "vol_trend",   # 20d avg volume / 120d avg volume
    "liq_trend",   # 20d avg dollar volume / 120d avg dollar volume
    "dist_52w",    # distance from 52-week high
]

# The selection pipeline may prune features (write data/cache/adopted_features.json).
# Honor the adopted set so a cached model trains/scs consistent with what was
# evaluated, but only when it is a subset of the configured list above so
# editing config.py still activates new features on a --retrain.
FEATURES_OVERRIDE_FILE = PROJECT_ROOT / "data" / "cache" / "adopted_features.json"


def _apply_adopted_features(configured: list[str]) -> list[str]:
    import json
    import os

    try:
        if os.path.exists(FEATURES_OVERRIDE_FILE):
            feats = json.loads(Path(FEATURES_OVERRIDE_FILE).read_text())
            if isinstance(feats, list) and feats and set(feats) <= set(configured):
                return feats
    except Exception:
        pass
    return configured


FEATURES = _apply_adopted_features(FEATURES)

NORMALIZATION = "rank"  # "rank" or "zscore" applied cross-sectionally per date
MIN_FEATURES_PRESENT = 11  # drop a snapshot row if fewer features are non-NaN
HORIZON_DAYS = 63         # forward return horizon (63 trading days)
TARGETS = ["y_excess", "y_riskadj", "y_rank"]  # candidate training targets
OUTCOME_EXCESS = "y_excess"     # primary realized outcome for honest evaluation
OUTCOME_RISKADJ = "y_riskadj"   # secondary realized outcome for honest evaluation
HOLDOUT_MONTHS = 12             # final untouched test period (last N labeled snapshots)
TUNING_TRIALS = 40              # Optuna trial budget (Part 3d)
ENSEMBLE_SEEDS = [41, 42, 43, 44, 45]  # seeds averaged for the chosen config (Part 3e)
TRIALS_FILE = PROJECT_ROOT / "data" / "trials.csv"
SIMPLEST_1SE = True  # pick simplest config within 1 std error of best trial

# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
MODEL_PARAMS = dict(
    n_estimators=500,
    max_depth=3,
    learning_rate=0.03,
    subsample=0.8,
    colsample_bytree=0.8,
    reg_lambda=2.0,
    min_child_weight=3.0,
    random_state=42,
    early_stopping_rounds=40,
    eval_metric="rmse",
)
TRAIN_TEST_GAP_DAYS = 63          # gap (trading days) between train and test
MIN_TRAIN_SNAPSHOTS = 12          # skip test years with less training data
EARLY_STOP_VAL_SNAPSHOTS = 3      # months of trailing train data used for it
IC_WARNING_THRESHOLD = 0.02       # warn if the average IC falls below this
MODEL_FILE = MODEL_DIR / "model.pkl"
MODEL_META_FILE = MODEL_DIR / "model_meta.json"
IMPORTANCES_FILE = OUTPUT_DIR / "feature_importances.csv"

DASHBOARD_FILE = OUTPUT_DIR / "dashboard.html"
PORTFOLIO_FILE = OUTPUT_DIR / "portfolio.json"
BETA_SUMMARY_FILE = OUTPUT_DIR / "beta_summary.json"
PRICE_FLAGS_FILE = OUTPUT_DIR / "price_flags.json"
AIRTABLE_PAYLOAD_FILE = OUTPUT_DIR / "airtable_payload.json"

# ---------------------------------------------------------------------------
# Risk screen (moderate-risk, long-term profile)
#
# "Beta" below is the Blume-adjusted 3-year WEEKLY beta vs SPY
# (0.33 + 0.67 * simple 3y weekly beta), computed in betas.py. The trailing
# 12-month daily beta stays only as an XGBoost model feature.
# ---------------------------------------------------------------------------
MAX_BLUME_BETA = 1.1
MAX_VOL_12M = 0.32            # 12-month annualized volatility, decimal
MAX_VOL_12M_RELAXED = 0.35    # relaxed tier if too few names pass
MIN_MAX_DRAWDOWN = -0.30      # trailing 12-month max drawdown, decimal
MIN_MAX_DRAWDOWN_RELAXED = -0.35
MIN_MARKET_CAP = 10_000_000_000  # $10B
MIN_PASSING = 30              # if fewer tickers pass, relax vol then drawdown
TOP_N = 15
STRONG_BUY_N = 5
DEBT_EQUITY_FLAG = 200.0      # flag (does not exclude) above this level

# ---------------------------------------------------------------------------
# Beta diagnostics (betas.py)
# ---------------------------------------------------------------------------
BENCHMARK_ALT = "SPY"
WEEKLY_BETA_WINDOW = 156      # trading weeks (~3 years) for the risk beta
WEEKLY_BETA_MIN_OBS = 104     # minimum weekly observations for a valid beta
BLUME_ALPHA = 0.33            # Blume beta = alpha + (1 - alpha) * raw beta
BLUME_BETA_RANGE = (-0.5, 4.5)  # sanity band; outside must be flagged in the summary
DIAG_TICKERS = ["XOM", "D", "SO", "KO", "CF", "AAPL", "MSFT", "JPM", "UNH",
                "CAT", "NEE", "HD", "PEP", "LIN", "GS"]

# ---------------------------------------------------------------------------
# Portfolio weighting (Part 3: convex LP over the 15 picks)
# ---------------------------------------------------------------------------
MIN_PORTFOLIO_WEIGHT = 0.03
MAX_PORTFOLIO_WEIGHT = 0.10
MAX_SECTOR_WEIGHT = 0.30
MAX_PORTFOLIO_BETA = 1.0
MAX_PORTFOLIO_VOL = 0.28
LP_SWAPS_MAX = 10
WEIGHT_METHOD_DESCRIPTION = (
    "convex LP on the 15 picks: maximize model-score-weighted return subject "
    "to sum(w)=1, 3-10% per name, <=30% per sector, portfolio Blume beta <= 1.0, "
    "weighted 12M vol <= 28%, and Strong-Buy weight >= t >= Buy weight."
)

# ---------------------------------------------------------------------------
# Airtable (exact column layout of the dashboard table)
# ---------------------------------------------------------------------------
AIRTABLE_FIELDS = [
    ("Ticker", "single line text"),
    ("Company Name", "single line text"),
    ("Sector", "single select or text"),
    ("Rating", "single select"),
    ("Model Score", "number"),
    ("Score Rank", "number (integer)"),
    ("Suggested Weight %", "number"),
    ("Price", "number"),
    ("Market Cap ($B)", "number"),
    ("Trailing P/E", "number"),
    ("Forward P/E", "number"),
    ("Price/Book", "number"),
    ("Dividend Yield %", "number"),
    ("ROE %", "number"),
    ("Profit Margin %", "number"),
    ("Revenue Growth %", "number"),
    ("Debt/Equity", "number"),
    ("Beta", "number"),
    ("Volatility %", "number"),
    ("Max Drawdown %", "number"),
    ("3M Return %", "number"),
    ("12M Return %", "number"),
    ("Filter Reason", "long text"),
    ("Last Updated", "date with time"),
]
AIRTABLE_FIELD_NAMES = [name for name, _ in AIRTABLE_FIELDS]
# stock_screener

A first-iteration XGBoost stock screener for a **moderate-risk, long-term
(6-7 year) investor**. It scores a universe of ~300 large-cap US stocks
(current S&P 500 constituents, with a hardcoded fallback), filters them for
risk and quality, picks the top 15, suggests weights, and pushes one row per
ticker to an Airtable table you can use as a dashboard.

> **IMPORTANT DISCLAIMER**: This is a **screening tool only**. The historical
> signal in price-only features is weak and noisy (typical walk-forward
> information coefficients are a few hundredths). Output is **not financial
> advice**. Do not act on it without your own research.

## How it works

1. **Data** (`data.py`): daily adjusted prices + volume for the last 8 years
   via `yfinance` (SPY as benchmark), cached to Parquet so repeated runs
   don't re-download. A current fundamentals snapshot (P/E, market cap, ROE,
   margins, sectors, etc.) is fetched per ticker and cached for a few hours.
2. **Features** (`features.py`): price-only features (momentum 1/3/6/12mo,
   reversal, volatility & downside volatility, skewness, max single-day move,
   beta & residual volatility vs SPY, 12-month max drawdown, volume/liquidity
   trend, distance from 52-week high) sampled at month-ends and normalized
   cross-sectionally per date. Fundamental snapshots are **never** used as
   model features (they are not point-in-time — using them would leak the
   future).
3. **Targets**: forward 63-trading-day excess return vs SPY, a risk-adjusted
   variant (dividing by trailing volatility), and a cross-sectional rank
   variant. The variant with the better walk-forward IC is kept.
4. **Selection** (`selection.py` + `evaluation.py` + `verify.py`): the last 12
   labeled months are a **holdout**, evaluated exactly **once** at the very end
   as a **check only**. It is NEVER used to select the model — `select_model`
   takes validation results only, chooses between ridge / the default XGB /
   the tuned 5-seed ensemble by validation mean IC, and prefers the simplest
   candidate within 0.5 standard errors. Tuning is Optuna, 40 trials, simplest
   config within one standard error preferred. Every model is reported with
   date-weighted IC, std, t-stat, positive fraction, and top-vs-bottom
   quintile spread, against the raw excess outcome and (separately labeled)
   the risk-adjusted outcome. Overlapping 63-day windows make t-stats
   optimistic, which is stated in the output.
5. **Beta diagnostics** (`betas.py`): same-day vs +/-1-day shifted
   correlation alignment check on six tickers, a 15-ticker comparison of the
   daily 252d beta, the 3-year weekly beta, the Blume-adjusted weekly beta
   (0.33 + 0.67 x raw) and the yfinance beta, plus a per-ticker price-quality
   scan (>40% single-day moves, >5-business-day gaps, runs of 5+ identical
   closes). Results are written to `output/beta_summary.json` and
   `output/price_flags.json`.
6. **Screen** (`screen.py`): percentile model score and hard risk filters
   (Blume-adjusted 3Y weekly beta ≤ 1.1, 12M vol ≤ 32%, 12M max drawdown ≥
   -30%, market cap ≥ $10B, no negative profit margin). If fewer than 30 names
   pass, the volatility cap (then the drawdown floor) is relaxed to 35% /
   -35% and the relaxation is logged. Quality screen: high debt/equity is only
   flagged when book equity is positive and large enough to be meaningful, and
   relabeled as "D/E may be distorted by buybacks"; missing fundamentals only
   flagged.
7. **Portfolio** (`portfolio.py`): a convex LP over the top-15 picks maximizes
   score-weighted allocation subject to sum(w)=1, 3-10% per name, ≤30% per
   sector, portfolio Blume beta ≤ 1.0, weighted 12M vol ≤ 28%, and
   Strong-Buy weight ≥ t ≥ Buy weight. Infeasible cases swap the highest-beta
   name out (≤10 times), then relax constraints with a loud warning. Stats are
   written to `output/portfolio.json`.
8. **Live tracking** (`tracking.py`, `evaluate_live.py`): every run appends
   the as-of date, ticker, model score and price to
   `data/predictions_log.csv` (no duplicate dates). Once a logged date's
   63-trading-day window has fully elapsed, `python evaluate_live.py` computes
   the realized excess return vs SPY and reports the live IC with a t-stat
   (and warns if it is not statistically distinguishable from zero).
9. **Airtable** (`airtable_sync.py`): upserts one row per ticker on the
   `Ticker` field, in batches of 10 with Airtable's 5 req/s rate limit
   respected (sleep + retry on 429). Every run also writes the full API-safe
   payload to `output/airtable_payload.json` so it can be inspected or
   verified even with `--no-airtable`.
10. **Dashboard** (`dashboard.py`): a single self-contained
    `output/dashboard.html` (inline CSS/JS, Chart.js 4.4.1 from cdnjs) with
    KPI cards, sector/weight/risk charts, expandable pick cards and a
    searchable "screened out" list. `python main.py --open` opens it in the
    browser.

## Setup

```bash
cd stock_screener
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env               # then fill in your Airtable details
```

macOS note: XGBoost needs the OpenMP runtime; if it fails to load, run
`brew install libomp`.

## Airtable credentials

Create a `.env` file in this directory:

```
AIRTABLE_TOKEN=pata...
AIRTABLE_BASE_ID=app...
AIRTABLE_TABLE_NAME=Stock Screener
```

Tokens come from https://airtable.com/create/tokens (give it access to the
base). Base IDs are visible in the URL of the base
(`https://airtable.com/appaBcDeF...`).

## Create the Airtable table

Create a base in Airtable, rename the default table to the value of
`AIRTABLE_TABLE_NAME`, and add **exactly** these fields (the tool checks on
startup and errors if any are missing, but never auto-creates fields):

| Field               | Type                      |
| ------------------- | ------------------------- |
| Ticker              | Single line text (primary field) |
| Company Name        | Single line text          |
| Sector              | Single select or text     |
| Rating              | Single select: Strong Buy, Buy, Neutral, Filtered Out |
| Model Score         | Number, 1 decimal         |
| Score Rank          | Number (integer)          |
| Suggested Weight %  | Number, 1 decimal         |
| Price               | Number, 2 decimals        |
| Market Cap ($B)     | Number, 1 decimal         |
| Trailing P/E        | Number                    |
| Forward P/E         | Number                    |
| Price/Book          | Number                    |
| Dividend Yield %    | Number                    |
| ROE %               | Number                    |
| Profit Margin %     | Number                    |
| Revenue Growth %    | Number                    |
| Debt/Equity         | Number                    |
| Beta                | Number, 2 decimals        |
| Volatility %        | Number, 1 decimal         |
| Max Drawdown %      | Number, 1 decimal         |
| 3M Return %         | Number                    |
| 12M Return %        | Number                    |
| Filter Reason       | Long text                 |
| Last Updated        | Date with time            |

`Beta` is the **Blume-adjusted 3-year weekly beta** vs SPY
(`0.33 + 0.67 x raw 3y weekly beta`); the trailing 12-month daily beta stays
a model feature only.

## Running

```bash
python main.py                 # full pipeline, then sync to Airtable
python main.py --no-airtable   # run without syncing
python main.py --retrain       # force model retraining (run after edits to config.py)
python main.py --force-download  # ignore the price cache
python main.py --open          # open output/dashboard.html in the browser
```

On the first run the model is selected with walk-forward validation (plus
target choice, feature pruning, tuning and the holdout) and saved to
`models/`. Later runs reuse it unless the feature fingerprint changes, the
universe size changes, or you pass `--retrain`. `python main.py --retrain`
re-runs the whole selection pipeline and prints (1) beta diagnostics
(alignment check, 15-ticker comparison table, price-quality scan),
(2) the Blume-beta table for every ticker sorted low→high, (3) the
portfolio LP block (status, swaps, relaxations, portfolio beta, weighted
volatility, sector weights), (4) IC/t-stat tables for every model and
baseline on validation and holdout (holdout clearly labeled "check only"),
(5) the Optuna trial log summary, (6) which model was selected from
validation only and why, and (7) the top-15 table. Feature importances are
written to `output/feature_importances.csv` and a self-contained dashboard
to `output/dashboard.html`.

## Verifying a run — `verify.py`

After any complete run, verify the definition-of-done:

```bash
python verify.py        # exit code 0 only if ALL 9 checks PASS
```

The nine checks: (1) NO HOLDOUT PEEKING — selection only sees validation
reports, and picks the same model when the holdout labels are replaced with
noise; (2) the t-stat disclaimer uses the selected model's validation t-stat;
(3) NO LOOKAHEAD — features rebuilt on prices truncated at a month-end equal
the full build to 1e-9; (4) beta alignment (same-day ≈ shifted corr);
(5) beta sanity (defensive/utility Blume betas positive; out-of-band flagged);
(6) price-data flags are a superset of a fresh scan; (7) the LP portfolio
meets every constraint; (8) the Airtable payload has all 300 rows with native
types and the exact field names; (9) the dashboard HTML exists and lists all
15 picks.

## Changing the universe and risk thresholds

Everything lives in `config.py`:

- **Universe**: active tickers are the current S&P 500 constituents
  (sector-balanced trim to `UNIVERSE_MAX`, TTL-cached),
  `FALLBACK_TICKERS` otherwise; SPY is added automatically.
- **Risk profile**: `MAX_BLUME_BETA`, `MAX_VOL_12M` / `MAX_VOL_12M_RELAXED`,
  `MIN_MAX_DRAWDOWN` / `MIN_MAX_DRAWDOWN_RELAXED`, `MIN_MARKET_CAP`,
  `MIN_PASSING`.
- **Beta**: `BLUME_ALPHA`, `WEEKLY_BETA_WINDOW`, `WEEKLY_BETA_MIN_OBS`,
  `BLUME_BETA_RANGE`, `DIAG_TICKERS`.
- **Model**: `MODEL_PARAMS`, `TRAIN_TEST_GAP_DAYS`, `MIN_TRAIN_SNAPSHOTS`,
  `IC_WARNING_THRESHOLD`, `TUNING_TRIALS`, `ENSEMBLE_SEEDS`, `HOLDOUT_MONTHS`.
- **Portfolio**: `TOP_N`, `STRONG_BUY_N`, `MIN_PORTFOLIO_WEIGHT`,
  `MAX_PORTFOLIO_WEIGHT`, `MAX_SECTOR_WEIGHT`, `MAX_PORTFOLIO_BETA`,
  `MAX_PORTFOLIO_VOL`, `LP_SWAPS_MAX`.

## Dashboard guidance (Airtable Interface Designer)

Airtable interfaces cannot be created via the API, so set the dashboard up
manually once the table is populated:

1. Open the base, click **Interfaces**, then **Create an interface**.
2. **Grid view**: add the *Stock Screener* data source with a view filtered
   to `Rating` in (Strong Buy, Buy), sorted by `Model Score` descending.
3. **Bar chart**: of `Suggested Weight %` by `Ticker`.
4. **Pie chart**: of `Suggested Weight %` by `Sector` (group the data by
   Sector).
5. **Summary number elements**: a portfolio-weighted beta and average
   volatility as custom formulas:
   - Portfolio-weighted beta
     `SUM(Beta * Suggested Weight %) / 100`
   - Average volatility
     `SUM(Volatility % * Suggested Weight %) / 100`
   - Plus a simple count of Strong Buy / Buy names.

Re-run `python main.py` whenever you want to refresh the data; rows are
upserted on `Ticker`, so the dashboard updates in place.

## Caching and notes

- Prices: `data/cache/prices.parquet`, refreshed only when stale.
- Fundamentals: `data/cache/fundamentals.parquet`, refreshed every
  `CACHE_FUNDAMENTALS_HOURS` (12) hours.
- Model: `models/model.pkl` + `models/model_meta.json`.

Known caveats:

- **Survivorship bias**: the universe is *today's* S&P 500 constituents, so
  delisted / fallen names are absent from training labels. Any backtest-style
  number is therefore optimistic and this tool is best treated as a current
  cross-sectional ranker, not a time-series backtest.
- Tickers with fewer than 5 years of history are skipped and recorded in
  `data/cache/skipped_universe.parquet` (retried at most once a day).
- yfinance is sometimes flaky — failed tickers are skipped and logged, not
  fatal. The achievable universe is persisted to
  `data/cache/active_universe.parquet`, so a temporarily-failed ticker does
  not force a re-download every run.
- Fundamentals are a *current* snapshot; any valuation ratios you see are
  "as of today", which is why they only inform the quality screen, never the
  model.
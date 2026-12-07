# Stock screener for a moderate-risk, long-term investor

**Problem:** rank ~300 large-cap U.S. stocks (current S&P 500 constituents), keep those that fit a moderate-risk profile, build a 15-stock portfolio, and sync the picks to Airtable.

**Methods**
- 16 price-only features (momentum, reversal, volatility, skew, beta, drawdown, liquidity trend, distance from 52-week high), sampled monthly and normalized cross-sectionally; fundamentals are not used as features because they are not point-in-time
- Target: 63-trading-day excess return vs SPY. Purged walk-forward validation compares ridge, XGBoost and an Optuna-tuned (40 trials) 5-seed XGBoost ensemble against momentum/low-vol baselines by information coefficient (IC); the last 12 months are a one-time holdout check
- Risk filters: Blume-adjusted 3-year weekly beta ≤ 1.1, 12-month volatility ≤ 32%, max drawdown ≥ −30%, market cap ≥ $10B
- Portfolio: linear program (SciPy HiGHS) maximizing score-weighted allocation with 3–10% per name, ≤ 30% per sector, portfolio beta ≤ 1.0
- Airtable upsert (batches of 10, rate-limit retries), live prediction tracking, an HTML dashboard, and `verify.py` (9 automated checks, e.g. no holdout peeking, no lookahead)

**Languages / libraries:** Python 3, pandas, NumPy, scikit-learn (ridge), XGBoost, Optuna, SciPy, yfinance, pyairtable, python-dotenv, pyarrow. See `requirements.txt` and `DETAILS.md`.

**How to run**
```bash
pip install -r requirements.txt
cp .env.example .env            # add your own Airtable token and base ID
python main.py --no-airtable    # full pipeline without Airtable; drop the flag to sync
python verify.py                # run after a full run
```

**Data:** daily prices and fundamentals from Yahoo Finance via `yfinance`, downloaded and cached on first run (the ~7 MB price cache and the trained model are not included).

**Results from the included run** (`output/portfolio.json`, model metadata from that run): ridge was selected on validation (mean IC 0.032, t-stat 0.96, 57 dates), so the signal is weak and not statistically distinguishable from zero. The 15-stock portfolio has beta 0.94 and weighted volatility 28%. This is a screening tool, not financial advice.

**Completed:** 09/2026

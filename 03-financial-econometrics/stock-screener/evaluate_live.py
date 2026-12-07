"""Evaluate the logged live predictions against realized forward returns.

For each logged (date, ticker) whose 63-trading-day forward window has fully
elapsed, compute the realized excess return vs SPY and the per-date live IC and
t-stat. Prints a table and compares to the in-sample validation reference.

Usage:
    python evaluate_live.py
    python evaluate_live.py --min-dates 6
"""

from __future__ import annotations

import argparse
import logging
import sys

import numpy as np
import pandas as pd

import config
import data
import evaluation as ev
import tracking

log = logging.getLogger("stock_screener.evaluate_live")


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s",
                        datefmt="%H:%M:%S")
    parser = argparse.ArgumentParser()
    parser.add_argument("--min-dates", type=int, default=6, help="minimum dates for a t-stat")
    args = parser.parse_args()

    df = tracking.load_predictions()
    if df.empty or "model_score" not in df:
        print("No logged predictions yet - run the pipeline first.")
        return 1
    print(f"Logged predictions: {len(df)} rows, dates {df['date'].min().date()}..{df['date'].max().date()}")

    prices = data.get_prices()
    rows = []
    for _, r in df.iterrows():
        date, ticker = r["date"], r["ticker"]
        if ticker not in prices or config.BENCHMARK not in prices:
            continue
        st = prices[ticker]["close"]
        spy = prices[config.BENCHMARK]["close"]
        if date not in st.index or date not in spy.index:
            continue
        i = st.index.get_loc(date)
        j = spy.index.get_loc(date)
        i63 = i + config.HORIZON_DAYS
        j63 = j + config.HORIZON_DAYS
        if i63 >= len(st) or j63 >= len(spy):
            continue  # forward window not yet fully realized -> not scored
        stock_ret = st.iloc[i63] / st.iloc[i] - 1.0
        spy_ret = spy.iloc[j63] / spy.iloc[j] - 1.0
        rows.append((date, ticker, r["model_score"], stock_ret - spy_ret))

    evals = pd.DataFrame(rows, columns=["date", "ticker", "score", "realized_excess"])
    if evals.empty:
        print("No logged dates have fully realized 63-day windows yet.")
        return 1

    evals["date"] = pd.to_datetime(evals["date"])
    print(f"Scored {len(evals)} rows with realized 63-day excess returns.")

    per_date = []
    for date, g in evals.groupby("date"):
        if len(g) < ev.MIN_IC_SAMPLE:
            continue
        ic = ev.spearman(g["score"].to_numpy(float), g["realized_excess"].to_numpy(float))
        per_date.append((date, len(g), ic))
    per_date = pd.DataFrame(per_date, columns=["date", "n", "ic"]).sort_values("date")
    if per_date.empty:
        print("Not enough tickers per date to compute ICs.")
        return 1

    ics = per_date["ic"].dropna()
    mean_ic = float(ics.mean())
    std_ic = float(ics.std(ddof=1)) if len(ics) > 1 else float("nan")
    tstat = mean_ic / (std_ic / np.sqrt(len(ics))) if len(ics) > 1 and std_ic == std_ic else float("nan")
    pos = float((ics > 0).mean())

    print("\nLIVE TRACKING (realized 63-trading-day excess returns vs SPY)")
    print("-" * 70)
    print("NOTE: overlapping horizons make the t-stat optimistic.")
    print(f"{'date':<12}{'n':>4}{'live IC':>9}{'cumulative':>12}")
    cum = ics.cumsum()
    for _, row in per_date.iterrows():
        print(f"{row['date'].date():<12}{int(row['n']):>4}{row['ic']:>9.3f}{cum.loc[row['date']]:>12.3f}")
    print("-" * 70)
    print(f"dates: {len(ics)} | date-weighted mean live IC: {mean_ic:.4f} | std: {std_ic:.4f} | "
          f"t-stat: {tstat:.2f} | positive fraction: {pos:.2f}")

    if len(ics) >= args.min_dates and abs(tstat) < 2.0:
        print(f"\nWARNING: |t-stat| {abs(tstat):.2f} < 2 -> the live signal is not "
              f"statistically distinguishable from zero at this point.")
    elif len(ics) < args.min_dates:
        print(f"\nToo few scored dates ({len(ics)}) to draw conclusions; keep logging.")
    print("\nLive tracking is a screening aid, not financial advice.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
"""Live tracking: log each run's scores so improvement can be measured honestly.

predictions_log.csv columns: date, ticker, model_score, score_pct, price, decision.
Only the current run's as-of date is appended per run; no duplicate (date, ticker).
"""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

import config

log = logging.getLogger("stock_screener.tracking")

PREDICTIONS_FILE = config.PROJECT_ROOT / "data" / "predictions_log.csv"


def log_predictions(frame: pd.DataFrame, as_of, score_series: pd.Series,
                    score_pct: pd.Series | None = None, decision: str = "") -> None:
    """Append today's cross-section scores to the tracking log (deduped)."""
    if score_series is None or score_series.empty:
        log.info("No scores to log (adopted model produced none).")
        return
    data_dir = config.PROJECT_ROOT / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    s = score_series.rename("model_score")
    pct = (score_pct.rename("score_pct") if score_pct is not None
           else (score_series.rank(pct=True) * 100.0).rename("score_pct"))
    price = pd.Series(frame["Price"], name="price")

    rows = pd.concat([s, pct, price], axis=1).reset_index()
    rows = rows.rename(columns={"index": "ticker"})
    rows.insert(0, "date", pd.Timestamp(as_of).normalize())
    rows["decision"] = decision
    rows = rows[["date", "ticker", "model_score", "score_pct", "price", "decision"]]

    old = pd.DataFrame()
    if Path(PREDICTIONS_FILE).exists():
        try:
            old = pd.read_csv(PREDICTIONS_FILE)
            old["date"] = pd.to_datetime(old["date"])
            if not old.empty and "ticker" not in old.columns:
                old = old.rename(columns={"symbol": "ticker"})
        except Exception as exc:
            log.warning("Could not read existing predictions log (%s); starting fresh.", exc)
            old = pd.DataFrame()
    if not old.empty:
        # drop any existing rows for the same date -> re-log today once
        key = pd.to_datetime(old["date"]).dt.normalize()
        old = old[~key.eq(pd.Timestamp(as_of).normalize())].copy()
        old = old.drop_duplicates(subset=["date", "ticker"], keep="last")
    merged = pd.concat([old, rows], ignore_index=True)
    merged.to_csv(PREDICTIONS_FILE, index=False)
    log.info("Predictions log: %d rows written (as-of %s, decision=%s)",
             len(rows), pd.Timestamp(as_of).date(), decision)


def load_predictions() -> pd.DataFrame:
    if not Path(PREDICTIONS_FILE).exists():
        return pd.DataFrame(columns=["date", "ticker", "model_score", "score_pct", "price"])
    df = pd.read_csv(PREDICTIONS_FILE)
    df["date"] = pd.to_datetime(df["date"])
    return df
"""Airtable sync: field validation, batched upserts, and null-safe values.

Credentials come from a .env file (never hardcoded):
    AIRTABLE_TOKEN, AIRTABLE_BASE_ID, AIRTABLE_TABLE_NAME
"""

from __future__ import annotations

import logging
import os
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from pyairtable import Table
import requests
from requests.exceptions import HTTPError

import config

log = logging.getLogger("stock_screener.airtable")

BATCH_SIZE = 10
RATE_LIMIT_SLEEP = 0.22  # seconds between requests (< 5 requests/second)

RATING_OPTIONS = {"Strong Buy", "Buy", "Neutral", "Filtered Out"}


# ---------------------------------------------------------------------------
# Setup & validation
# ---------------------------------------------------------------------------
def get_table() -> Table | None:
    # Only read THIS project's .env - do not let python-dotenv walk up to a
    # parent directory's .env (that would silently load unrelated credentials).
    load_dotenv(dotenv_path=config.PROJECT_ROOT / ".env", override=False)
    token = os.getenv("AIRTABLE_TOKEN")
    base_id = os.getenv("AIRTABLE_BASE_ID")
    table_name = os.getenv("AIRTABLE_TABLE_NAME")
    missing = [n for n, v in (("AIRTABLE_TOKEN", token), ("AIRTABLE_BASE_ID", base_id),
                              ("AIRTABLE_TABLE_NAME", table_name)) if not v]
    if missing:
        log.error("Missing Airtable env vars: %s. Copy .env.example to .env and fill them in.",
                  ", ".join(missing))
        return None
    try:
        return Table(token, base_id, table_name)
    except Exception as exc:
        log.error("Airtable table '%s' could not be resolved in the base: %s. "
                  "Check AIRTABLE_BASE_ID, AIRTABLE_TABLE_NAME, and that the "
                  "token has access to that base/table.", table_name, exc)
        raise SystemExit(1)


def validate_schema(table: Table) -> None:
    schema = table.schema()
    existing = {f.name for f in schema.fields}
    missing = [name for name in config.AIRTABLE_FIELD_NAMES if name not in existing]
    if missing:
        log.error("Airtable table '%s' is missing required fields:\n  - %s\n"
                  "Create the table with the exact column layout in README.md "
                  "(the tool never auto-creates fields).",
                  table.name, "\n  - ".join(missing))
        raise SystemExit(1)
    log.info("Airtable table schema OK (%d/%d required fields present).",
             len(config.AIRTABLE_FIELD_NAMES) - len(missing), len(config.AIRTABLE_FIELD_NAMES))


# ---------------------------------------------------------------------------
# Sanitization (Airtable rejects NaN, inf, and numpy scalar types)
# ---------------------------------------------------------------------------
def _number(value, decimals: int = 2) -> float | None:
    if value is None:
        return None
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    if isinstance(v, float) and (np.isnan(v) or np.isinf(v)):
        return None
    return round(v, decimals)


def _text(value) -> str | None:
    if value is None:
        return None
    if isinstance(value, float) and np.isnan(value):
        return None
    text = str(value).strip()
    if not text or text.lower() in ("nan", "nat", "none"):
        return None
    return text[:100000]


def _select(value, valid: set[str]) -> str | None:
    text = _text(value)
    if text is None:
        return None
    if text not in valid:
        # Airtable single-select will auto-create via typecast; keep as-is.
        return text
    return text


def _datetime_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.000Z")


def build_records(frame: pd.DataFrame, as_of: pd.Timestamp) -> list[dict]:
    """Convert the screen result frame into Airtable records (API-safe)."""
    records, errors = [], 0
    for ticker, row in frame.iterrows():
        rec = {
            "Ticker": str(ticker),
            "Company Name": _text(row.get("Company Name")),
            "Sector": _select(row.get("Sector"), set()),
            "Rating": _select(row.get("Rating"), RATING_OPTIONS),
            "Model Score": _number(row.get("Model Score"), 1),
            "Score Rank": _number(row.get("Score Rank"), 0),
            "Suggested Weight %": _number(row.get("Suggested Weight %"), 1),
            "Price": _number(row.get("Price"), 2),
            "Market Cap ($B)": _number(row.get("Market Cap ($B)"), 1),
            "Trailing P/E": _number(row.get("Trailing P/E"), 1),
            "Forward P/E": _number(row.get("Forward P/E"), 1),
            "Price/Book": _number(row.get("Price/Book"), 1),
            "Dividend Yield %": _number(row.get("Dividend Yield %"), 1),
            "ROE %": _number(row.get("ROE %"), 1),
            "Profit Margin %": _number(row.get("Profit Margin %"), 1),
            "Revenue Growth %": _number(row.get("Revenue Growth %"), 1),
            "Debt/Equity": _number(row.get("Debt/Equity"), 1),
            "Beta": _number(row.get("Beta"), 2),
            "Volatility %": _number(row.get("Volatility %"), 1),
            "Max Drawdown %": _number(row.get("Max Drawdown %"), 1),
            "3M Return %": _number(row.get("3M Return %"), 1),
            "12M Return %": _number(row.get("12M Return %"), 1),
            "Filter Reason": _text(row.get("Filter Reason")),
            "Last Updated": _datetime_utc(),
        }
        if rec["Rating"] is None:
            errors += 1
            rec["Rating"] = "Filtered Out"
        records.append(rec)
    if errors:
        log.warning("%d records had no valid Rating; marked as Filtered Out.", errors)
    return records


# ---------------------------------------------------------------------------
# Sync
# ---------------------------------------------------------------------------
def build_payload(frame: pd.DataFrame, as_of: pd.Timestamp) -> dict:
    """Full 300-row payload with API-safe values, written to disk every run
    so verify.py can inspect it even with --no-airtable."""
    records = build_records(frame, as_of)
    return {
        "as_of": pd.Timestamp(as_of).isoformat(),
        "count": len(records),
        "universe_size": len(config.TICKERS),
        "records": records,
    }


def sync(table: Table, records: list[dict]) -> dict:
    """Upsert in batches of 10, respecting Airtable's 5 req/s limit."""
    created = updated = 0
    for i in range(0, len(records), BATCH_SIZE):
        chunk = records[i:i + BATCH_SIZE]
        for attempt in range(6):
            try:
                result = table.batch_upsert(
                    chunk, key_fields=["Ticker"], replace=True, typecast=True
                )
                created += int(result.get("created") or 0)
                updated += int(result.get("updated") or 0)
                log.info("  synced %d records (created=%s updated=%s)", len(chunk),
                         result.get("created"), result.get("updated"))
                break
            except HTTPError as exc:
                if exc.response is not None and exc.response.status_code == 429:
                    wait = 1.5 * (attempt + 1)
                    log.warning("  Airtable rate limit hit; sleeping %.1fs and retrying ...", wait)
                    time.sleep(wait)
                else:
                    log.error("  Airtable returned %s (%s); retrying ...",
                              exc.response.status_code if exc.response else "?",
                              exc)
                    time.sleep(1.0)
            except requests.RequestException as exc:
                log.error("  request failed (%s); retrying ...", exc)
                time.sleep(1.0)
        else:
            log.error("  giving up on a batch after retries")
        time.sleep(RATE_LIMIT_SLEEP)
    return {"created": created, "updated": updated}


def run_sync(frame: pd.DataFrame, as_of: pd.Timestamp) -> None:
    table = get_table()
    if table is None:
        log.error("Airtable sync requested but credentials are missing "
                  "(see .env.example). Full pipeline output still generated.")
        raise SystemExit(1)
    validate_schema(table)
    records = build_records(frame, as_of)
    log.info("Upserting %d records to Airtable (batch of %d) ...", len(records), BATCH_SIZE)
    result = sync(table, records)
    log.info("Airtable sync complete: %d created, %d updated.", result["created"], result["updated"])
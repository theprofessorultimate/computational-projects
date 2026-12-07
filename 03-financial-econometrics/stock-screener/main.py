"""stock_screener: end-to-end run.

Usage:
    python main.py                  # full pipeline + Airtable sync
    python main.py --no-airtable    # skip Airtable sync
    python main.py --retrain        # re-run the full selection pipeline
    python main.py --force-download # ignore the price cache
    python main.py --open           # open output/dashboard.html in a browser

Output (always, after any run whose selection is cached, refreshed on --retrain):
  1. Beta diagnostics: shifted-correlation checks, the 15-ticker comparison
     table (daily 252d beta, 3Y weekly raw + Blume, yfinance beta), and the
     per-ticker price-quality scan (>40% moves, >5-business-day gaps, 5+
     identical closes). Blume-adjustment = 0.33 + 0.67 * raw 3Y weekly beta.
  2. Blume-beta table for the whole universe, sorted low -> high, with the
     count of negative betas.
  3. IC / t-stat tables for every model and baseline on the validation folds
     and on the untouched 12-month holdout (check only; selection NEVER uses
     the holdout - see PART 1) for the raw excess and risk-adjusted outcome.
  4. Hyperparameter trial log summary (best of 40 trials is optimistic).
  5. Which model was selected from VALIDATION ONLY and why.
  6. Portfolio block: LP status, swaps/relaxations, portfolio beta, weighted
     volatility, and sector weights (constraints in config.py).
  7. Top 15 table with ratings and LP weights.
  8. output/dashboard.html (self-contained; generated after every run).
"""

from __future__ import annotations

import argparse
import logging
import pickle
import sys
from datetime import datetime

import pandas as pd

import airtable_sync
import betas
import config
import dashboard
import data
import evaluation as ev
import features
import portfolio
import screen as screen_mod
import selection as sel
import tracking

log = logging.getLogger("stock_screener")


def setup_logging() -> None:
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter(
        "%(asctime)s %(levelname)-7s %(name)s: %(message)s", datefmt="%H:%M:%S"))
    root = logging.getLogger("stock_screener")
    root.setLevel(logging.INFO)
    for name in ("stock_screener", "features", "evaluation", "selection", "data", "screen"):
        ch = logging.getLogger(name)
        ch.handlers.clear()
        ch.addHandler(handler)
        ch.propagate = False


def main() -> int:
    setup_logging()
    parser = argparse.ArgumentParser(description="XGBoost stock screener + Airtable sync")
    parser.add_argument("--retrain", action="store_true", help="force the selection pipeline")
    parser.add_argument("--no-airtable", action="store_true", help="skip Airtable sync")
    parser.add_argument("--force-download", action="store_true",
                        help="ignore the price cache and re-download")
    parser.add_argument("--open", action="store_true",
                        help="open output/dashboard.html in the default browser")
    args = parser.parse_args()

    config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    config.MODEL_DIR.mkdir(parents=True, exist_ok=True)
    started = datetime.now()

    # 1. Prices (cached); then and only then lock the universe to exactly the
    #    tickers we actually have so the rest of the pipeline never re-downloads.
    prices = data.get_prices(force=args.force_download)
    config.TICKERS = data.active_tickers()
    fundas = data.get_fundamentals()
    log.info("==== pipeline start (achievable universe: %d tickers) ====", len(config.TICKERS))

    # 2. Features (price-only, no leakage).
    log.info("Building daily features ...")
    daily, calendar = features.build_daily_features(prices)
    datasets = features.prepare_datasets(daily, calendar, prices)
    log.info("Features: %d monthly snapshots (%s .. %s) over %d tickers; labels through %s.",
             len(datasets.dates), datasets.dates.min().date(), datasets.dates.max().date(),
             len(datasets.train.index.get_level_values("ticker").unique()), datasets.as_of.date())

    log.info("Computing Blume-adjusted 3-year weekly betas (%d tickers) ...", len(config.TICKERS))
    blume = betas.blume_weekly_beta(prices, config.TICKERS)
    datasets.raw["blume_beta"] = blume
    sector_map = {t: (screen_mod.fundamental_text(fundas, t, "sector") or "") for t in config.TICKERS}
    beta_summary = betas.build_beta_summary(prices, config.TICKERS, sector_map)
    beta_summary["as_of"] = str(datasets.as_of.date())
    scan = betas.scan_price_quality(prices)
    _write_json(config.BETA_SUMMARY_FILE, beta_summary)
    _write_json(config.PRICE_FLAGS_FILE, scan)
    n_neg = sum(1 for d in beta_summary["tickers"].values() if (d.get("blume_beta") or 0) < 0)
    log.info("Beta diagnostics ready: %d/300 negative Blume betas; %d price flags.",
             n_neg, len(scan.get("big_moves", [])) + len(scan.get("gaps", [])) + len(scan.get("identical_runs", [])))

    # 3. Honest model selection (validation-only decisions, see PART 1).
    if args.retrain or not _cache_valid():
        log.info("Running the full selection pipeline (this is the slow part, ~5-15 min) ...")
        result = sel.run_selection(datasets.train, calendar, run_id=sel.make_run_id())

        F = datasets.train
        scorer = sel.scoring_model(result["decision"], F, result["target"],
                                   result["meta"]["params_if_xgboost"])
        if result["decision"] in ("ensemble_tuned", "xgb_default"):
            sel.adopt_default(result["meta"]["params_if_xgboost"],
                              meta_extra={"run_id": result["meta"]["run_id"]})
        _save_model(scorer, result)

        log.info("Selection finished in %.1fs (run %s).",
                 result["run_time_s"], result["meta"]["run_id"])
    else:
        result, scorer = _load_cached()
        target = result["target"]
        log.info("Using cached model from run %s (decision=%s target=%s); "
                 "use --retrain to re-run selection.",
                 result["meta"]["run_id"], result["meta"]["decision"], target)

    # 4. Screen and rank, then the LP portfolio (Part 3).
    log.info("Scoring the latest cross-section (%s) and screening ...", datasets.as_of.date())
    frame, flags, relax_info = screen_mod.screen(datasets, scorer, fundas)
    pt = portfolio.build_portfolio(frame)
    _write_json(config.PORTFOLIO_FILE, pt)
    log.info("LP status: %s (swaps=%d, relaxations=%d).",
             pt["lp_status"], pt["swaps_used"], len(pt["relaxations"]))

    # 5. Terminal output (all required blocks).
    print_beta_diagnostics(blume, beta_summary, scan, fundas)
    print_beta_table(blume, beta_summary)
    print_portfolio(pt)
    print_ic_tables(result)
    print_decision(result)
    print_trials(result)
    print_summary(frame, datasets.as_of)

    # 6. Live tracking: append today's scores (deduped by date).
    preds = features.prediction_frame(scorer, datasets.live)
    tracking.log_predictions(frame, datasets.as_of, preds,
                             score_pct=preds.rank(pct=True) * 100.0,
                             decision=result["meta"]["decision"])

    # 7. Airtable: build the always-written payload, sync only without --no-airtable.
    payload = airtable_sync.build_payload(frame, datasets.as_of)
    _write_json(config.AIRTABLE_PAYLOAD_FILE, payload)
    log.info("Airtable payload: %d records written to %s.", payload["count"], config.AIRTABLE_PAYLOAD_FILE)
    if args.no_airtable:
        log.info("--no-airtable set: skipping sync.")
    else:
        airtable_sync.run_sync(frame, datasets.as_of)

    # 8. Dashboard (self-contained) + optional --open.
    dash = _build_dashboard_data(frame, flags, pt, datasets, result["meta"], n_neg, relax_info)
    dash_path = dashboard.build_dashboard(dash)
    log.info("Dashboard written to %s", dash_path)
    if args.open:
        import webbrowser
        webbrowser.open("file://" + dash_path)
        log.info("Opened dashboard in the browser.")

    log.info("Pipeline finished in %.1fs.", (datetime.now() - started).total_seconds())
    log.info("Screening output is a research tool, not financial advice.")
    return 0


def _write_json(path, obj) -> None:
    import json
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, default=str)


# ---------------------------------------------------------------------------
# Model cache
# ---------------------------------------------------------------------------
def _cache_valid() -> bool:
    if not config.MODEL_FILE.exists() or not config.MODEL_META_FILE.exists():
        return False
    try:
        meta = _read_meta()
        same_feats = (meta.get("features") == config.FEATURES)
        same_universe = (meta.get("universe_size") == len(config.TICKERS))
        same_fingerprint = (meta.get("feature_fingerprint") == sel.feature_fingerprint())
        return same_feats and same_universe and same_fingerprint
    except Exception:
        return False


def _read_meta() -> dict:
    import json
    with open(config.MODEL_META_FILE) as fh:
        return json.load(fh)


def _save_model(scorer, result) -> None:
    import json
    meta = dict(result["meta"])
    meta["val_excess"] = result["val_summary"].to_dict("records")
    meta["val_riskadj"] = ev.make_summary(result["val_reports_riskadj"]).to_dict("records")
    meta["hold_excess"] = result["hold_summary_excess"].to_dict("records")
    meta["hold_riskadj"] = result["hold_summary_riskadj"].to_dict("records")
    meta["run_time_s"] = result["run_time_s"]
    with open(config.MODEL_FILE, "wb") as fh:
        pickle.dump(scorer, fh)
    with open(config.MODEL_META_FILE, "w") as fh:
        json.dump(meta, fh, indent=2)
    # Persist the adopted feature set so every later run (no --retrain) is
    # consistent with the evaluated/trained model instead of re-training.
    config.CACHE_DIR.mkdir(parents=True, exist_ok=True)
    with open(config.FEATURES_OVERRIDE_FILE, "w") as fh:
        json.dump(meta["features"], fh)
    log.info("Saved model + meta to %s / %s", config.MODEL_FILE, config.MODEL_META_FILE)


def _load_cached() -> tuple[dict, object]:
    with open(config.MODEL_FILE, "rb") as fh:
        scorer = pickle.load(fh)
    meta = _read_meta()
    result = {"meta": meta, "decision": meta["decision"], "target": meta["target"],
              "val_summary": pd.DataFrame(meta["val_excess"]),
              "val_riskadj": pd.DataFrame(meta["val_riskadj"]),
              "hold_excess": pd.DataFrame(meta["hold_excess"]),
              "hold_riskadj": pd.DataFrame(meta["hold_riskadj"])}
    return result, scorer


# ---------------------------------------------------------------------------
# Required terminal output (Part 1-5 deliverables)
# ---------------------------------------------------------------------------
def print_beta_diagnostics(blume: pd.Series, beta_summary: dict, scan: dict, fundas) -> None:
    from tabulate import tabulate
    print("\nBETA DIAGNOSTICS - ALIGNMENT CHECK (same-day vs +/-1-day shifted corr)")
    print("Same-day return correlation should exceed the shifted ones for all names.")
    six = [t for t in config.DIAG_TICKERS[:6] if t in blume.index]
    shifted = betas.shifted_corrs(data.get_prices(), six)
    shifted.index.name = "Ticker"
    print(tabulate(shifted.reset_index(), headers="keys", tablefmt="simple",
                   showindex=False, floatfmt=",.3f"))

    print("\nBETA COMPARISON TABLE (15 tickers across >=5 sectors)")
    diag = betas.beta_diagnostics(data.get_prices(), config.DIAG_TICKERS).reset_index()
    diag.columns = ["Ticker", "Daily 252d", "Weekly 3Y raw", "Weekly 3Y Blume", "YFinance", "Weekly obs"]
    print(tabulate(diag, headers="keys", tablefmt="simple", showindex=False,
                   floatfmt=",.3f"))
    print("Blume-adjustment: 0.33 + 0.67 * raw 3-year weekly beta (risk metric only).")

    print("\nPRICE-DATA QUALITY SCAN")
    print(f"  single-day moves > 40%%: {len(scan['big_moves'])} "
          f"(shown: {scan['big_moves'][:5]}{'...' if len(scan['big_moves']) > 5 else ''})")
    print(f"  gaps > 5 business days:  {len(scan['gaps'])} "
          f"(shown: {scan['gaps'][:3]}{'...' if len(scan['gaps']) > 3 else ''})")
    print(f"  runs of 5+ identical closes: {len(scan['identical_runs'])} "
          f"(shown: {scan['identical_runs'][:3] if scan['identical_runs'] else 'none'})")

    neg = sorted(t for t, d in beta_summary["tickers"].items()
                 if (d.get("blume_beta") or 0) < 0)
    print(f"  tickers with NEGATIVE Blume beta: {len(neg)} -> {neg}")
    flagged = [t for t, d in beta_summary["tickers"].items() if d.get("flagged")]
    print(f"  tickers flagged (insufficient history / outside [-0.5, 4.5]): {flagged or 'none'}")


def print_beta_table(blume: pd.Series, beta_summary: dict) -> None:
    from tabulate import tabulate
    body = pd.DataFrame({
        "Ticker": blume.index,
        "Blume 3Y Weekly Beta": blume.values,
        "Flagged": [beta_summary["tickers"][t]["flagged"] for t in blume.index],
    }).sort_values("Blume 3Y Weekly Beta", na_position="last")
    print("\nBETA TABLE - BLUME-ADJUSTED 3Y WEEKLY BETA vs SPY (sorted low -> high)")
    print("Blume = 0.33 + 0.67 * raw weekly beta. This is the risk-filter Beta;")
    print("the trailing 12M daily beta remains an XGB model feature only.")
    print(tabulate(body, headers="keys", tablefmt="simple", showindex=False,
                   stralign="left", floatfmt=",.2f"))


def print_portfolio(pt: dict) -> None:
    from tabulate import tabulate
    print("\nPORTFOLIO CONSTRUCTION (LP - constraints in config.py)")
    print(f"  LP status: {pt['lp_status']} | swaps used: {pt['swaps_used']} | "
          f"relaxations: {pt['relaxations'] or 'none'}")
    print(f"  Portfolio Blume 3Y weekly beta: {pt['portfolio_beta']:.3f} "
          f"(cap {config.MAX_PORTFOLIO_BETA:.2f})")
    print(f"  Weighted 12M volatility: {pt['weighted_vol']*100:.2f}% "
          f"(cap {config.MAX_PORTFOLIO_VOL*100:.0f}%)")
    sec = pd.DataFrame({"Sector": list(pt["sector_weights"]),
                        "Weight %": [v * 100 for v in pt["sector_weights"].values()]})
    print(tabulate(sec.sort_values("Weight %", ascending=False), headers="keys",
                   tablefmt="simple", showindex=False, floatfmt=",.2f"))
    print("  Strong Buy weight(s) >= t-index >= Buy weights (LP tiering).")


def print_ic_tables(result) -> None:
    from tabulate import tabulate
    print("\nWALK-FORWARD VALIDATION (raw 63d excess return vs SPY) - date-weighted monthly IC")
    _note()
    print(tabulate(result["val_summary"], headers="keys", tablefmt="simple",
                   showindex=False, floatfmt=",.3f", stralign="left"))
    print("  MODEL SELECTED FROM THESE VALIDATION NUMBERS ONLY (PART 1), never the holdout.")
    print("\nWALK-FORWARD VALIDATION (risk-adjusted excess return; second, clearly-labeled table)")
    _note()
    print(tabulate(result["val_riskadj"], headers="keys", tablefmt="simple",
                   showindex=False, floatfmt=",.3f", stralign="left"))
    n_d = None
    if len(result["hold_excess"]):
        row = result["hold_excess"].iloc[0] if hasattr(result["hold_excess"], "iloc") else result["hold_excess"][0]
        n_d = int(row["n_dates"])
    print("\nHOLDOUT (last 12 labeled months, evaluated ONCE; raw 63d excess return)")
    print("  (%s dates, COARSE CHECK ONLY - never used to select the model.)"
          % (f"{n_d:>3d}" if n_d is not None else "(no rows)"))
    _note()
    print(tabulate(result["hold_excess"], headers="keys", tablefmt="simple",
                   showindex=False, floatfmt=",.3f", stralign="left"))
    print("\nHOLDOUT (risk-adjusted excess return; second, clearly-labeled table)")
    _note()
    print(tabulate(result["hold_riskadj"], headers="keys", tablefmt="simple",
                   showindex=False, floatfmt=",.3f", stralign="left"))


def _note() -> None:
    print("(overlapping forward windows make t-stats optimistic; treat t>2 as suggestive only)")


def _best_row(df: pd.DataFrame) -> pd.Series | None:
    if df is None or df.empty or "mean_ic" not in df:
        return None
    return df.sort_values("mean_ic", ascending=False).iloc[0]


def print_decision(result) -> None:
    meta = result["meta"]
    decision = meta["decision"]
    print("\nADOPTED MODEL:", decision.upper())
    print(meta.get("reason", "see log"))
    print("Selected from VALIDATION data only (select_model); the 12-month holdout")
    print("was evaluated as a check ONLY and never changed this choice.")
    if decision == "ensemble_tuned":
        print("Final scorer: 5-seed XGB ensemble on all labeled data.")
        print("Params:", meta.get("chosen_params"))
    elif decision == "xgb_default":
        print("Final scorer: default-parameter XGBoost (simpler than the tuned model")
        print("within the 0.5-SE parsimony band on validation).")
    elif decision == "ridge":
        print("Final scorer: ridge regression (the simplest model that won).")
    elif decision == "low_vol":
        print("Final scorer: pure low-volatility signal (the simplest model that won).")
    elif decision == "momentum_12_1":
        print("Final scorer: pure 12-1 momentum signal (the simplest model that won).")


def print_trials(result) -> None:
    from tabulate import tabulate
    meta = result["meta"]
    df = result.get("trials_df")
    if df is None or df.empty:
        try:
            df = pd.read_csv(config.TRIALS_FILE)
        except Exception:
            df = pd.DataFrame()
    if df is None or df.empty:
        print("\nTRIAL LOG: none available (cached run).")
        return
    print(f"\nTRIAL LOG (optuna, n={len(df)}, best mean IC {df['mean_ic'].max():.4f})")
    print("Best-of-40 Optuna trials: the validation score of the best trial is optimistic.")
    cols = ["trial", "max_depth", "learning_rate", "min_child_weight", "subsample",
            "colsample_bytree", "reg_lambda", "mean_ic", "tstat", "spread", "complexity"]
    print(tabulate(df[cols].sort_values("mean_ic", ascending=False).head(12),
                   headers="keys", tablefmt="simple", showindex=False,
                   floatfmt=",.4f", stralign="right"))
    if meta.get("chosen_params"):
        print("Simplest-within-1SE chosen params:", meta["chosen_params"])


def print_summary(frame, as_of) -> None:
    from tabulate import tabulate
    top = frame[frame["Selected"]].sort_values("Model Score", ascending=False)
    cols = ["Ticker", "Company Name", "Sector", "Rating", "Model Score",
            "Suggested Weight %", "Beta", "Volatility %", "Max Drawdown %",
            "3M Return %", "12M Return %"]
    print()
    print(f"TOP PICKS AS OF {as_of.date()} (model screening only - not advice)")
    print(tabulate(top[cols].reset_index(drop=True), headers="keys", tablefmt="simple",
                   floatfmt=",.1f", stralign="left"))
    total = top["Suggested Weight %"].sum()
    print(f"\nTotal suggested weight: {total:.1f}%  "
          f"({'OK' if abs(total - 100.0) < 0.75 else 'NOT 100% - CHECK'})"
          f"  (deviations under ~0.75pp are display rounding of 1-decimal weights)")
    print(f"Weighting rule: {config.WEIGHT_METHOD_DESCRIPTION}")
    print()


def _build_dashboard_data(frame, flags, pt, datasets, meta, n_neg, relax_info) -> dict:
    """Assemble the JSON payload for dashboard.build_dashboard."""
    picks_set = set(pt["picks"])
    picks = []
    for t in pt["picks"]:
        r = frame.loc[t]
        picks.append({
            "ticker": t, "company": r["Company Name"], "sector": r["Sector"],
            "rating": r["Rating"], "score": _fd(float(r["Model Score"])) if pd.notna(r["Model Score"]) else 0.0,
            "weight": _fd(float(r["Suggested Weight %"])),
            "beta": _fd(float(r["Beta"]) if pd.notna(r["Beta"]) else 0.0),
            "vol": _fd(float(r["Volatility %"]) if pd.notna(r["Volatility %"]) else 0.0),
            "mdd": _fd(float(r["Max Drawdown %"]) if pd.notna(r["Max Drawdown %"]) else 0.0),
            "price": _fd(float(r["Price"]) if pd.notna(r["Price"]) else 0.0),
            "trailing_pe": _fd(float(r["Trailing P/E"])) if pd.notna(r["Trailing P/E"]) else None,
            "forward_pe": _fd(float(r["Forward P/E"])) if pd.notna(r["Forward P/E"]) else None,
            "price_book": _fd(float(r["Price/Book"])) if pd.notna(r["Price/Book"]) else None,
            "dividend_yield": _fd(float(r["Dividend Yield %"])) if pd.notna(r["Dividend Yield %"]) else None,
            "roe": _fd(float(r["ROE %"])) if pd.notna(r["ROE %"]) else None,
            "profit_margin": _fd(float(r["Profit Margin %"])) if pd.notna(r["Profit Margin %"]) else None,
            "revenue_growth": _fd(float(r["Revenue Growth %"])) if pd.notna(r["Revenue Growth %"]) else None,
            "debt_equity": _fd(float(r["Debt/Equity"])) if pd.notna(r["Debt/Equity"]) else None,
            "market_cap_b": _fd(float(r["Market Cap ($B)"])) if pd.notna(r["Market Cap ($B)"]) else None,
            "ret_3m": _fd(float(r["3M Return %"])) if pd.notna(r["3M Return %"]) else 0.0,
            "ret_12m": _fd(float(r["12M Return %"])) if pd.notna(r["12M Return %"]) else 0.0,
            "notes": list(flags.get(t, [])),
        })
    screened_out = []
    for t in frame.index:
        if t in picks_set:
            continue
        r = frame.loc[t]
        screened_out.append({
            "ticker": t, "company": r["Company Name"], "sector": r["Sector"],
            "rating": r["Rating"], "reason": r["Filter Reason"],
            "score": _fd(float(r["Model Score"])) if pd.notna(r["Model Score"]) else None,
        })
    model = {
        "decision": meta.get("decision"),
        "val_mean_ic": meta.get("selected_val_mean_ic"),
        "val_tstat": meta.get("selected_val_tstat"),
        "holdout_mean_ic": meta.get("holdout_val_mean_ic"),
        "holdout_n_dates": meta.get("holdout_n_dates"),
    }
    max_sector = max(pt["sector_weights"].values()) * 100.0
    return {
        "as_of": str(datasets.as_of.date()),
        "model": model,
        "kpis": {
            "beta": pt["portfolio_beta"],
            "weighted_vol": pt["weighted_vol"] * 100.0,
            "picks": len(pt["picks"]),
            "passing": int(frame["Passed"].sum()),
            "max_sector": _fd(max_sector),
        },
        "picks": picks,
        "screened_out": screened_out,
        "sector_weights": {k: round(v * 100.0, 2) for k, v in pt["sector_weights"].items()},
        "negative_blume_count": n_neg,
        "notes": list(relax_info or []),
    }


def _fd(x: float) -> float:
    return float(round(x, 2))


if __name__ == "__main__":
    sys.exit(main())
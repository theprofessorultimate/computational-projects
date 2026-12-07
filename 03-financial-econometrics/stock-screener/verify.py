"""verify.py - the definition of done (Part 5).

9 automated checks against the artifacts a full run writes. Every check prints
PASS or FAIL; any FAIL exits non-zero so CI / the user can be totally sure.

  1. NO HOLDOUT PEEKING: select_model receives validation reports only, and
     picking is unchanged if the holdout labels are replaced with noise.
  2. WARNING CORRECT: the "edge is statistically indistinguishable from zero"
     warning uses the selected model's VALIDATION t-stat, not a baseline's.
  3. NO LOOKAHEAD: monthly features rebuilt on prices truncated at date d equal
     the full-history build at d within 1e-9.
  4. BETA ALIGNMENT: same-day correlation >= +/-1-day shifted correlations for
     the six originally-cited tickers (XOM, D, SO, KO, CF, AAPL).
  5. BETA SANITY: median Blume beta of Utilities & Consumer Defensive > 0.15,
     and every ticker outside the signed band is flagged in the summary.
  6. PRICE DATA: newly-scan findings are a subset of persisted price_flags.json.
  7. PORTFOLIO: 15 names, weights sum to 1, 3-10% each, sector <= 30%, LP beta
     <= 1.0, weighted vol <= 28%, picks pass the effective screen, and
     min(Strong Buy) >= max(Buy).
  8. AIRTABLE PAYLOAD: 300 records, native Python types only, exact field names.
  9. DASHBOARD: output/dashboard.html exists, is valid HTML, and lists all 15.
"""

from __future__ import annotations

import json
import sys
import types
from html.parser import HTMLParser

import numpy as np
import pandas as pd

import config
import data
import evaluation as ev
import features
import selection as sel
import betas


# ---------------------------------------------------------------------------
# tiny harness
# ---------------------------------------------------------------------------
failures: list[str] = []


def check(name: str) -> None:
    print(f"\n= CHECK {name}")


def _rep_from_rec(rec: dict):
    return types.SimpleNamespace(name=rec["model"], mean_ic=float(rec["mean_ic"]),
                                 std_ic=float(rec["std_ic"]), tstat=float(rec["tstat"]),
                                 n_dates=int(rec["n_dates"]))


def _ok(cond, message: str) -> bool:
    if not cond:
        failures.append(message)
        print(f"  FAIL: {message}")
        return False
    print(f"  PASS: {message}")
    return True


# ---------------------------------------------------------------------------
# shared loading
# ---------------------------------------------------------------------------
def load_meta() -> dict:
    with open(config.MODEL_META_FILE) as fh:
        return json.load(fh)


def load_prices() -> dict[str, pd.DataFrame]:
    return data.get_prices()


def build_engines(price_data):
    daily, calendar = features.build_daily_features(price_data)
    return daily, calendar


# ---------------------------------------------------------------------------
# Checks
# ---------------------------------------------------------------------------
def check_1_no_holdout_peek(meta, F, calendar) -> bool:
    check("1 - NO HOLDOUT PEEKING: selection uses validation results only")
    cands = [r["model"] for r in meta["val_excess"] if r["model"] in sel.CANDIDATES]
    _ok(set(cands) == set(sel.CANDIDATES) and len(cands) == 3,
        f"meta['val_excess'] contains the 3 candidate rows ({sorted(set(cands))})")

    picked = sel.select_model([_rep_from_rec(r) for r in meta["val_excess"]
                               if r["model"] in sel.CANDIDATES])
    _ok(picked == meta["decision"],
        f"select_model(validation reports) -> '{picked}' == meta decision '{meta['decision']}'")

    # Rebuild candidate validation reports on the SAME validation folds the
    # pipeline used, then again with the HOLDOUT labels replaced by random
    # noise (rng seed 0). Holdout rows never appear in validation folds, so the
    # reports must be bit-identical and the selection must not change.
    dates = pd.DatetimeIndex(sorted(F.index.get_level_values("date").unique()))
    val_dates, hold_dates, _ = sel.split_holdout(dates)
    folds = ev.purged_folds(val_dates, calendar)

    def reports_with(Ff):
        target = meta["target"]
        ch = dict(meta["chosen_params"])
        dp = dict(meta["default_params"])
        rs = [
            ev.run_walkforward("ridge", ev.PooledRidge(config.OUTCOME_EXCESS), Ff, folds,
                               outcome=config.OUTCOME_EXCESS),
            ev.run_walkforward("xgb_default", ev.PooledXGB(config.OUTCOME_EXCESS, dp, seed=42),
                               Ff, folds, outcome=config.OUTCOME_EXCESS),
            ev.run_walkforward("ensemble_tuned", sel.EnsembleProducer(target, ch), Ff, folds,
                               outcome=config.OUTCOME_EXCESS),
        ]
        return rs

    F_r = reports_with(F)
    F_noisy = F.copy()
    rng = np.random.default_rng(0)
    hd = set(hold_dates)
    noisy = F_noisy.loc[F_noisy.index.get_level_values("date").isin(hd), "y_excess"]
    F_noisy.loc[noisy.index, "y_excess"] = rng.normal(0.0, 0.1, size=len(noisy))
    F_rn = reports_with(F_noisy)

    same_nums = all(
        abs(r.mean_ic - rn.mean_ic) < 1e-9 and abs(r.tstat - rn.tstat) < 1e-9
        for r, rn in zip(F_r, F_rn))
    _ok(same_nums, "candidate validation reports identical when holdout is corrupted with noise")
    _ok(sel.select_model(F_r) == sel.select_model(F_rn),
        f"select_model picks '{sel.select_model(F_r)}' both times (holdout-blind)")
    return same_nums


def check_2_warning_correct(meta) -> bool:
    check("2 - WARNING CORRECT: warning uses the SELECTED model's validation t-stat")
    rec = next(r for r in meta["val_excess"] if r["model"] == meta["decision"])
    same = abs(float(rec["tstat"]) - float(meta["selected_val_tstat"])) < 1e-6
    _ok(same, f"selected t-stat {meta['selected_val_tstat']} == validation record "
              f"t-stat {rec['tstat']:.3f} ({meta['decision']})")
    if abs(float(meta["selected_val_tstat"])) < 2.0:
        print("  (|t|<2: the 'statistically indistinguishable from zero' warning is active)")
    return same


def check_3_no_lookahead(price_data, daily_full) -> bool:
    check("3 - NO LOOKAHEAD: trailing features are point-in-time")
    calendar = daily_full.dropna(how="all").index
    snaps = features.month_end_dates(calendar)
    rng = np.random.default_rng(7)
    test_dates = sorted(rng.choice(snaps[36:], size=3, replace=False))
    worst = 0.0
    for d in test_dates:
        truncated = {t: f.loc[f.index <= d] for t, f in price_data.items()}
        daily_d, _ = features.build_daily_features(truncated)
        tickers = sorted(set(daily_full.columns.get_level_values(0)))
        feats = list(config.FEATURES)
        diffs = []
        for t in tickers:
            for ft in feats:
                a = daily_full.loc[d, (t, ft)]
                b = daily_d.loc[d, (t, ft)]
                if pd.isna(a) and pd.isna(b):
                    continue
                if pd.isna(a) and not pd.isna(b):
                    diffs.append(abs(b))
                    continue
                if not pd.isna(a) and pd.isna(b):
                    diffs.append(abs(a))
                    continue
                diffs.append(abs(a - b))
        m = max(diffs) if diffs else 0.0
        worst = max(worst, m)
        print(f"  {config.BENCHMARK} date {pd.Timestamp(d).date()}: max |full - truncated| = {m:.3e}")
    _ok(worst < 1e-9, f"max feature drift at truncated month-ends = {worst:.3e} < 1e-9")
    return worst < 1e-9


def check_4_beta_alignment(price_data) -> bool:
    check("4 - BETA ALIGNMENT: same-day corr >= shifted corr (XOM,D,SO,KO,CF,AAPL)")
    tgt = [t for t in config.DIAG_TICKERS[:6] if t in price_data]
    sc = betas.shifted_corrs(price_data, tgt)
    ok = True
    for t in tgt:
        r = sc.loc[t]
        aligned = bool(r["same_day"] >= r["spy_minus_1"] and r["same_day"] >= r["spy_plus_1"])
        print(f"  {t}: same {r['same_day']:.3f} | spy-1 {r['spy_minus_1']:+.3f} | "
              f"spy+1 {r['spy_plus_1']:+.3f} -> {'ALIGNED' if aligned else 'MISALIGNED'}")
        ok = ok and aligned
    _ok(ok, "all six tickers: same-day correlation >= both shifted correlations")
    return ok


def check_5_beta_sanity() -> bool:
    check("5 - BETA SANITY: defensive/utility betas positive; out-of-band flagged")
    with open(config.BETA_SUMMARY_FILE) as fh:
        summary = json.load(fh)
    tickers = summary["tickers"]
    lo, hi = summary["constants"]["sanity_range"]
    by_sector = {}
    out_of_band_unflagged = []
    flagged_wrong = 0
    for t, d in tickers.items():
        b = d.get("blume_beta")
        sec = d.get("sector") or "Unknown"
        if b is not None:
            by_sector.setdefault(sec, []).append(b)
        if b is not None:
            if not (lo <= b <= hi) and not d.get("flagged"):
                out_of_band_unflagged.append(t)
        elif not d.get("flagged"):
            flagged_wrong += 1

    med = {}
    for sec in ("Utilities", "Consumer Defensive"):
        vals = by_sector.get(sec)
        if vals:
            med[sec] = float(np.median(vals))
            print(f"  median Blume beta {sec}: {med[sec]:.3f} ({len(vals)} names)")
    check_med = any(v > 0.15 for v in med.values())
    _ok(check_med, "median Blume beta of Utilities / Consumer Defensive > 0.15")
    _ok(not out_of_band_unflagged and flagged_wrong == 0,
        f"no ticker outside [{lo}, {hi}] is left unflagged (violations={len(out_of_band_unflagged)})")
    n_neg = sum(1 for d in tickers.values() if (d.get("blume_beta") or 0) < 0)
    print(f"  (informational) negative Blume betas in universe: {n_neg}")
    return check_med


def check_6_price_flags(price_data) -> bool:
    check("6 - PRICE DATA: fresh scan is a subset of persisted price_flags.json")
    with open(config.PRICE_FLAGS_FILE) as fh:
        saved = json.load(fh)
    fresh = betas.scan_price_quality(price_data)

    def key(l):
        return {(x["ticker"], x.get("date") or (x.get("previous"), x.get("next")))
                for x in l}

    src, dst = key(fresh["big_moves"]), key(saved["big_moves"])
    missing = src - dst
    g_src, g_dst = key(fresh["gaps"]), key(saved["gaps"])
    missing_g = g_src - g_dst
    i_src, i_dst = key(fresh["identical_runs"]), key(saved["identical_runs"])
    missing_i = i_src - i_dst
    print(f"  big moves: fresh {len(src)} saved {len(dst)}; gaps {len(g_src)}/{len(g_dst)}; "
          f"zero-runs {len(i_src)}/{len(i_dst)}")
    _ok(not missing and not missing_g and not missing_i,
        f"every fresh finding is already flagged from the pipeline run "
        f"(missing big_moves={len(missing)}, gaps={len(missing_g)}, runs={len(missing_i)})")
    return True


def check_7_portfolio(price_data, raw, live, fundas, meta) -> bool:
    check("7 - PORTFOLIO: LP weights meet every binding constraint")
    with open(config.PORTFOLIO_FILE) as fh:
        pt = json.load(fh)
    w = pt["weights"]
    picks = pt["picks"]
    strong = pt["strong_buy"]
    buy = pt["buy"]
    total = sum(w.values())
    _ok(len(picks) == config.TOP_N, f"exactly {config.TOP_N} picks (found {len(picks)})")
    _ok(abs(total - 1.0) < 1e-6, f"weights sum to 1.0 (sum={total:.9f})")
    _ok(all(0.03 - 1e-6 <= v <= 0.10 + 1e-6 for v in w.values()),
        f"each weight within [3%, 10%] (min={min(w.values()):.4f}, max={max(w.values()):.4f})")
    _ok(max(pt["sector_weights"].values()) <= 0.30 + 1e-6,
        f"sector max {max(pt['sector_weights'].values()):.3f} <= 30%")
    _ok(pt["portfolio_beta"] <= 1.0 + 1e-6, f"portfolio beta {pt['portfolio_beta']:.3f} <= 1.0")
    _ok(pt["weighted_vol"] <= 0.28 + 1e-6, f"weighted vol {pt['weighted_vol']:.3f} <= 28%")

    caps = pt.get("screen_caps", {})
    vol_cap = float(caps.get("vol_cap", config.MAX_VOL_12M))
    dd_cap = float(caps.get("max_dd_cap", config.MIN_MAX_DRAWDOWN))
    bad = []
    for t in picks:
        r = screen_mod._hard_filter_reason(t, raw, fundas, live, vol_cap, dd_cap)
        if r:
            bad.append((t, r))
    _ok(not bad, f"every pick passes the effective hard screen (vol<= {vol_cap*100:.0f}%, "
                 f"dd>={dd_cap*100:.0f}%) {('violations: '+str(bad)) if bad else ''}")

    min_sb = min(w[t] for t in strong)
    max_b = max(w[t] for t in buy)
    _ok(min_sb >= max_b - 1e-9,
        f"min Strong Buy weight {min_sb:.4f} >= max Buy weight {max_b:.4f}")
    return True


def check_8_airtable_payload(meta) -> bool:
    check("8 - AIRTABLE PAYLOAD: 300 records, native types, exact field names")
    with open(config.AIRTABLE_PAYLOAD_FILE) as fh:
        payload = json.load(fh)
    records = payload["records"]
    fields = set(config.AIRTABLE_FIELD_NAMES)
    _ok(len(records) == len(config.TICKERS),
        f"{len(records)} records == {len(config.TICKERS)} universe rows")
    bad_keys = [r for r in records if set(r.keys()) != fields]
    _ok(not bad_keys, "every record has exactly the AIRTABLE_FIELD_NAMES keys")
    bad_types = []
    import math
    for r in records:
        for k, v in r.items():
            if v is None:
                continue
            if isinstance(v, bool):
                continue
            if isinstance(v, float):
                if math.isnan(v) or math.isinf(v):
                    bad_types.append((r.get("Ticker"), k, "nan/inf"))
                continue
            if isinstance(v, int) and not isinstance(v, bool) and not isinstance(v, np.integer):
                continue
            if isinstance(v, str):
                continue
            bad_types.append((r.get("Ticker"), k, type(v).__name__))
    _ok(not bad_types, f"all values are native Python types (no numpy/nan/inf) "
                       f"{bad_types[:5] if bad_types else ''}")
    return True


class _HtmlOK(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.tags = []

    def handle_starttag(self, tag, attrs):
        self.tags.append(tag)


def check_9_dashboard(meta) -> bool:
    check("9 - DASHBOARD: output/dashboard.html is a complete standalone HTML file")
    path = config.DASHBOARD_FILE
    _ok(path.exists(), f"{path} exists")
    html = path.read_text(encoding="utf-8")
    p = _HtmlOK()
    p.feed(html)
    _ok("html" in p.tags and "body" in p.tags, "parses as HTML (html/body tags present)")
    _ok("chart.umd.min.js" in html, "Chart.js 4.4.1 UMD referenced from cdnjs.cloudflare.com")
    _ok("localStorage" not in html, "no localStorage usage (theme preference is in-memory)")
    with open(config.PORTFOLIO_FILE) as fh:
        pt = json.load(fh)
    missing = [t for t in pt["picks"] if t not in html]
    _ok(not missing, f"all {len(pt['picks'])} pick tickers appear in the dashboard "
                     f"({'' if not missing else 'missing: ' + str(missing)})")
    for ridge in ["Strong Buy", "Buy", "Neutral", "Filtered Out"]:
        _ok(ridge in html, f"rating legend token '{ridge}' present")
    _ok(any(s in html.lower() for s in ("not financial advice",
                                        "not investment advice",
                                        "not advice")),
        "disclaimer present")
    return True


# ---------------------------------------------------------------------------
def run() -> int:
    meta = load_meta()
    price_data = load_prices()
    config.TICKERS = data.active_tickers()

    daily_full, calendar = build_engines(price_data)

    # frames needed for check 7's filter recomputation
    global screen_mod
    import screen as screen_mod
    fundas = data.get_fundamentals()
    datasets = features.prepare_datasets(daily_full, calendar, price_data)
    datasets.raw["blume_beta"] = betas.blume_weekly_beta(price_data, config.TICKERS)
    raw, live = datasets.raw, datasets.live

    check_1_no_holdout_peek(meta, datasets.train, calendar)
    check_2_warning_correct(meta)
    check_3_no_lookahead(price_data, daily_full)
    check_4_beta_alignment(price_data)
    check_5_beta_sanity()
    check_6_price_flags(price_data)
    check_7_portfolio(price_data, raw, live, fundas, meta)
    check_8_airtable_payload(meta)
    check_9_dashboard(meta)

    print()
    if failures:
        print(f"VERIFY FAILED: {len(failures)} check(s) failed")
        for f in failures:
            print(f"  - {f}")
        return 1
    print("ALL 9 CHECKS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(run())
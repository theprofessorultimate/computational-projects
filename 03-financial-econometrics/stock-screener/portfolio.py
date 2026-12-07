"""Portfolio construction (Part 3): LP weights over the 15 picks.

Objective (maximize score-weighted return):
    maximize  sum_i w_i * score_i
    s.t.      sum_i w_i = 1
              w_i in [3%, 10%] for every pick
              sum(w_i) per sector <= 30%
              sum(w_i * blume_beta_i) <= 1.0
              sum(w_i * vol_12m_i)     <= 28% (annualized)
              Strong Buy tier: w_i >= t ; Buy tier: w_j <= t;  t in (0, 1)

Solved with scipy.optimize.linprog (HiGHS). Infeasible handling, in order:
  1. swap the highest-beta pick for the next highest-scored passing name (<=10);
  2. relax the beta cap (+0.05 up to 1.5), then vol (+0.01 up to 0.40), then
     the sector cap (+0.02 up to 0.50), printing a LOUD warning.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from scipy.optimize import linprog

import config

log = logging.getLogger("stock_screener.portfolio")


# ---------------------------------------------------------------------------
# LP solver
# ---------------------------------------------------------------------------
def _solve(picks: list[str], scores: pd.Series, blume: pd.Series, vol: pd.Series,
           sector: pd.Series, sb: list[str], buy: list[str],
           beta_cap: float, vol_cap: float, sector_cap: float,
           bounds_w: tuple[float, float] | None = None) -> dict | None:
    n = len(picks)
    idx = {t: i for i, t in enumerate(picks)}
    c = np.array([-float(scores[t]) for t in picks] + [0.0])  # minimize -obj => maximize obj
    rows_ub, b = [], []

    # sector-inequality rows
    for sec in {sector[t] for t in picks}:
        row = np.zeros(n + 1)
        for t in picks:
            if sector[t] == sec:
                row[idx[t]] = 1.0
        rows_ub.append(row)
        b.append(sector_cap)

    # beta + vol agency rows
    row = np.array([float(blume.get(t, np.nan) or 0.0) for t in picks] + [0.0])
    rows_ub.append(row)
    b.append(beta_cap)
    row = np.array([float(vol.get(t, np.nan) or 0.0) for t in picks] + [0.0])
    rows_ub.append(row)
    b.append(vol_cap)

    # Strong-Buy tier: w_i >= t  <=>  t - w_i <= 0
    # Buy tier:        w_j <= t  <=>  w_j - t <= 0
    for t in sb:
        row = np.zeros(n + 1)
        row[idx[t]] = -1.0
        row[n] = 1.0
        rows_ub.append(row)
        b.append(0.0)
    for t in buy:
        row = np.zeros(n + 1)
        row[idx[t]] = 1.0
        row[n] = -1.0
        rows_ub.append(row)
        b.append(0.0)

    A_eq = np.ones((1, n + 1))
    A_eq[0, n] = 0.0
    b_eq = [1.0]

    lo, hi = bounds_w or (config.MIN_PORTFOLIO_WEIGHT, config.MAX_PORTFOLIO_WEIGHT)
    bounds = [(lo, hi)] * n + [(0.0, 1.0)]

    res = linprog(c, A_ub=np.array(rows_ub), b_ub=np.array(b),
                  A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")
    if not res.success:
        return None
    w = dict(zip(picks, [float(x) for x in res.x[:n]]))
    return {"weights": w, "t": float(res.x[n]), "status": res.status,
            "message": str(res.message)}


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------
def build_portfolio(frame: pd.DataFrame) -> dict:
    """Compute LP weights for the top-15 picks. frame = full screened universe."""
    candidates = frame[frame["Passed"]].sort_values(
        "Model Score", ascending=False, na_position="last")
    picks = list(candidates.index[: config.TOP_N])
    scores = pd.to_numeric(frame["Model Score"], errors="coerce") / 100.0
    blume = pd.to_numeric(frame["Beta"], errors="coerce")
    vol = pd.to_numeric(frame["vol_12m"], errors="coerce")  # decimal (0.xx)
    sector = frame["Sector"].fillna("Unknown").astype(str)

    if len(picks) < config.TOP_N:
        log.warning("Only %d picks passed the screen (< %d). Using all of them.", len(picks), config.TOP_N)

    order = sorted(picks, key=lambda t: (scores[t] if scores[t] == scores[t] else -1.0),
                   reverse=True)
    sb = order[: config.STRONG_BUY_N]
    buy = [t for t in order[config.STRONG_BUY_N:]]

    beta_cap, vol_cap, sector_cap = (config.MAX_PORTFOLIO_BETA,
                                     config.MAX_PORTFOLIO_VOL,
                                     config.MAX_SECTOR_WEIGHT)
    swaps, relaxations = 0, []

    result = _solve(picks, scores, blume, vol, sector, sb, buy,
                    beta_cap, vol_cap, sector_cap)

    # 1. Swap high-beta names out for later candidates (score order). Track
    #    dropped names so we never re-add the same ticker and oscillate.
    dropped: set[str] = set()
    while result is None and swaps < config.LP_SWAPS_MAX and len(picks) > 1:
        high_beta = sorted(picks, key=lambda t: (blume.get(t, 1e9) or 1e9), reverse=True)[0]
        rest = [t for t in candidates.index if t not in picks and t not in dropped]
        if not rest:
            break
        repl = rest[0]
        picks = [repl if t == high_beta else t for t in picks]
        dropped.add(high_beta)
        sb = sorted(picks, key=lambda t: (scores[t] if scores[t] == scores[t] else -1.0),
                    reverse=True)[: config.STRONG_BUY_N]
        buy = [t for t in picks if t not in sb]
        swaps += 1
        log.info("  Infeasible LP: swapping %s (beta %.2f) for %s ...",
                 high_beta, blume.get(high_beta, float("nan")), repl)
        result = _solve(picks, scores, blume, vol, sector, sb, buy,
                        beta_cap, vol_cap, sector_cap)

    # 2. Relaxation ladder (loud).
    step = 0
    while result is None and step < 3:
        if step == 0:
            beta_cap = min(beta_cap + 0.05, 1.5)
            relaxations.append(f"LP relaxed portfolio beta to {beta_cap:.2f}")
            log.warning("LP infeasible with strict caps -> RELAXED portfolio beta to %s.", beta_cap)
        elif step == 1:
            vol_cap = min(vol_cap + 0.01, 0.40)
            relaxations.append(f"LP relaxed weighted volatility to {vol_cap:.2f}")
            log.warning("LP infeasible -> RELAXED weighted volatility to %s.", vol_cap)
        else:
            sector_cap = min(sector_cap + 0.02, 0.50)
            relaxations.append(f"LP relaxed sector cap to {sector_cap:.2f}")
            log.warning("LP infeasible -> RELAXED sector cap to %s.", sector_cap)
        result = _solve(picks, scores, blume, vol, sector, sb, buy,
                        beta_cap, vol_cap, sector_cap)
        step += 1

    # 3. Closest feasible solution: drop the most likely binding agency caps
    #    one at a time, then relax minimum weights (loud).
    if result is None:
        for name, kw in (
            ("LP still infeasible at caps -> used closest feasible solution (weighted-vol constraint dropped)",
             {"vol_cap": 1.0, "beta_cap": 1.5, "sector_cap": 0.50}),
            ("LP still infeasible at caps -> used closest feasible solution (sector cap dropped)",
             {"vol_cap": 0.40, "beta_cap": 1.5, "sector_cap": 1.0}),
            ("LP still infeasible at caps -> used closest feasible solution (portfolio-beta constraint dropped)",
             {"vol_cap": 0.40, "beta_cap": 99.0, "sector_cap": 0.50}),
        ):
            result = _solve(picks, scores, blume, vol, sector, sb, buy,
                            beta_cap=kw["beta_cap"], vol_cap=kw["vol_cap"],
                            sector_cap=kw["sector_cap"])
            if result is not None:
                relaxations.append(name)
                log.warning("%s", name)
                break
        else:
            for lo in (0.02, 0.01, 0.005, 0.001):
                result = _solve(picks, scores, blume, vol, sector, sb, buy,
                                beta_cap=1.5, vol_cap=0.40, sector_cap=0.50,
                                bounds_w=(lo, config.MAX_PORTFOLIO_WEIGHT))
                if result is not None:
                    name = f"LP infeasible with 3%% min weight -> closest feasible solution at min weight {lo:.1%}"
                    relaxations.append(name)
                    log.warning("%s", name)
                    break

    if result is None:
        raise RuntimeError(
            "LP infeasible even after swaps + full relaxation ladder + "
            "closest-feasible fallbacks; nothing to emit.")

    w = result["weights"]
    wsum = float(np.sum(list(w.values())))
    # normalize tiny float residue so sum == 1 within 1e-9
    if abs(wsum - 1.0) > 1e-9:
        w = {t: v / wsum for t, v in w.items()}

    portfolio_beta = float(np.sum([w[t] * (blume.get(t, 0.0) or 0.0) for t in picks]))
    weighted_vol = float(np.sum([w[t] * (vol.get(t, 0.0) or 0.0) for t in picks]))
    sector_weights = {}
    for sec in {sector[t] for t in picks}:
        sector_weights[str(sec)] = round(float(np.sum([w[t] for t in picks if sector[t] == sec])), 6)

    # Keep frame ratings authoritative: every portfolio pick is Strong Buy/Buy,
    # previously-picked names that got swapped out fall back to Neutral.
    was_selected = frame["Selected"].astype(bool)
    for t in picks:
        frame.loc[t, "Rating"] = "Strong Buy" if t in sb else "Buy"
        frame.loc[t, "Selected"] = True
        frame.loc[t, "Suggested Weight %"] = round(w[t] * 100.0, 1)
    for t in frame.index[was_selected & ~frame.index.isin(picks)]:
        frame.loc[t, "Rating"] = "Neutral"
        frame.loc[t, "Selected"] = False
        frame.loc[t, "Suggested Weight %"] = 0.0

    return {
        "weights": w,
        "t": float(result["t"]),
        "picks": list(picks),
        "strong_buy": list(sb),
        "buy": list(buy),
        "portfolio_beta": round(portfolio_beta, 4),
        "weighted_vol": round(weighted_vol, 4),
        "sector_weights": sector_weights,
        "swaps_used": swaps,
        "relaxations": relaxations,
        "lp_status": result["message"],
        "screen_caps": dict(frame.attrs.get("screen_caps", {})),
    }
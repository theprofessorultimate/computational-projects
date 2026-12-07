"""Shared configuration: paths, seeds, experiment parameters, personas, plotting style and colours.

Every experiment parameter quoted in RESULTS_SUMMARY.md is defined here (and only here).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

# --- paths --------------------------------------------------------------------------------------------
SA = Path(__file__).resolve().parents[1]
REPO = SA.parent
CONSOLIDATED = REPO / "consolidated"
if str(CONSOLIDATED) not in sys.path:
    sys.path.insert(0, str(CONSOLIDATED))          # so `import dynamic_topsis` is the submitted model
FIG = SA / "figures"
FIGX = FIG / "extras"
RES = SA / "results"
CACHE = SA / "cache"
for _p in (FIG, FIGX, RES, CACHE):
    _p.mkdir(parents=True, exist_ok=True)

# --- time steps and decision rules ---------------------------------------------------------------------
BASE_YEAR = 2026                                   # t = 0 in the repo (assemble.BASE_YEAR)
STEP_YEARS = list(range(2026, 2042))               # t = 0..15
HORIZONS = {5: 2031, 10: 2036, 15: 2041}
COMBINED = "combined"
RULES = [2031, 2036, 2041, COMBINED]               # h = 5, 10, 15 and the combined future-oriented rule


def rule_label(r, short=False):
    if r == COMBINED:
        return "Combined" if short else "Combined (mean of h = 5, 10, 15)"
    h = r - BASE_YEAR
    return f"h = {h}" if short else f"h = {h} ({r})"


# --- seeds and experiment parameters -----------------------------------------------------------------------
SEED = 20261116


def rng(offset: int = 0) -> np.random.Generator:
    return np.random.default_rng(SEED + offset)


OAT_GRID = np.linspace(0.0, 2.0, 81)               # category weight multiplier (x baseline 1/8)
ENTROPY_NOISE = [0.05, 0.10, 0.20, 0.30]           # lognormal sigma of multiplicative noise on within-category weights
ENTROPY_DRAWS = 5000
DIRICHLET_ALPHA = [8, 16, 32, 64, 128, 256, 512]   # alpha_total; per-category alpha = alpha_total * mean weight
DIRICHLET_DRAWS = 10000
DIRICHLET_ALPHA_MAIN = 64
PERSONA_ALPHA = 64
PERSONA_DRAWS = 10000
LAMBDA_GRID = np.linspace(0.0, 1.0, 101)
FORECAST_DRAWS = 2000
FORECAST_SD_SCALES = [1.0, 2.0]
DAMPING_PHI = 0.9
RECENT_WINDOW = 7
BACKTEST_HOLDOUT = 5
MIN_TRAIN_OBS = 5                                  # same minimum as the repo (assemble.MIN_OBS)

# --- categories (names exactly as in the repo) -----------------------------------------------------------
CATEGORIES = ["Economic", "Healthcare", "Education", "Personal Safety and Community Stability",
              "Environment", "Youth", "Transportation", "City investment"]
CAT_SHORT = {"Economic": "Economic", "Healthcare": "Healthcare", "Education": "Education",
             "Personal Safety and Community Stability": "Safety & stability", "Environment": "Environment",
             "Youth": "Youth", "Transportation": "Transportation", "City investment": "City investment"}
BASE_CAT = np.full(8, 1 / 8)


def _persona(high: dict, rest: float) -> np.ndarray:
    w = np.array([high.get(c, rest) for c in CATEGORIES])
    assert abs(w.sum() - 1) < 1e-12 and w.min() >= 0.03, w
    return w


PERSONAS = {
    "Career-driven": dict(
        high="Economic, Education",
        why="economic opportunity and education/talent; the model has no technology category",
        w=_persona({"Economic": 0.30, "Education": 0.28}, 0.07)),
    "Budget-conscious": dict(
        high="Economic, Transportation",
        why="affordability (rent burden, home value/income, poverty are Economic metrics) and car-free mobility",
        w=_persona({"Economic": 0.30, "Transportation": 0.25}, 0.075)),
    "Safety-first": dict(
        high="Safety & stability, Healthcare",
        why="personal safety, community stability and health/mental-health care access",
        w=_persona({"Personal Safety and Community Stability": 0.30, "Healthcare": 0.25}, 0.075)),
    "Balanced": dict(high="none (equal)", why="baseline: equal 1/8 category weights", w=BASE_CAT.copy()),
    "Quality of life": dict(
        high="Environment, Youth, City investment",
        why="environment/climate, youth community and public services/recreation (library and parks spending)",
        w=_persona({"Environment": 0.20, "Youth": 0.20, "City investment": 0.20}, 0.08)),
}

# --- figure style -------------------------------------------------------------------------------------
FULL_W, HALF_W = 6.5, 3.2
# Okabe-Ito (colour-blind safe), yellow dropped (too light on white)
OKABE_ITO = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#000000"]
OTHER_GREY = "#9A9A9A"


def apply_style():
    import matplotlib as mpl
    mpl.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman", "Nimbus Roman", "STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix", "font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8, "axes.spines.top": False,
        "axes.spines.right": False, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5, "grid.color": "#E3E3E3", "grid.linewidth": 0.5,
        "axes.edgecolor": "black", "text.color": "black", "axes.labelcolor": "black", "xtick.color": "black",
        "ytick.color": "black", "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
        "legend.frameon": False, "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 300,
    })


def save(fig, name: str, extra: bool = False):
    d = FIGX if extra else FIG
    fig.savefig(d / f"{name}.pdf")
    fig.savefig(d / f"{name}.png", dpi=300)

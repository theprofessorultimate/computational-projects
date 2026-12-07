# HiMCM 2026 (Problem A): Dynamic TOPSIS with time-varying entropy weights

**Question:** which large U.S. city is best for a high schooler to live in, now and over the next 15 years?

**Methods**
- City-by-year panels for 594 cities (65k+ residents), 2010–2024, across 8 categories and 39 criteria (`abhi-entropy/`)
- Entropy weight method recomputed every year within each category, with weight-vs-time curves chosen by AICc
- Per-city OLS trend forecasts of every metric, with cross-validated imputation for gaps
- Dynamic TOPSIS (`consolidated/dynamic_topsis/`): at each step t = 0..15 (2026–2041), the entropy weights are recomputed from that year's projected decision matrix; each category gets 1/8; vector-normalized TOPSIS
- Sensitivity analysis (`sensitivity-analysis/`): one-at-a-time weight sweeps, Dirichlet Monte Carlo (10,000 draws), student personas, leave-one-category-out, alternative forecast forms, hold-out and rolling-origin backtests

**Languages / libraries:** Python 3.10+, pandas, NumPy, SciPy, matplotlib, statsmodels, geopandas (notebook rebuild only). See `requirements.txt`.

**How to run**
```bash
pip install -r requirements.txt
cd abhi-entropy && jupyter nbconvert --to notebook --execute abhi_entropy_weights.ipynb   # uses included data/clean
cd .. && python consolidated/dynamic_topsis/run.py      # needs consolidated/data/master_dataset.csv (see Data)
cd sensitivity-analysis && python run_all.py
```

**Data:** ACS 5-year, BLS LAUS, County Health Rankings, NHTSA FARS, FBI Crime Data Explorer, NCES CCD, and Census TIGER/PEP (download code is in the notebook). The cleaned panels for 4 categories are in `abhi-entropy/data/clean/`. The combined `master_dataset.csv` (9 MB) and the other 4 categories' inputs come from the team's shared competition datasets and are not included, so `consolidated/` cannot be fully rerun from this repo alone. `consolidated/results/decision_matrices.csv` (24 MB) is also left out; `run.py` regenerates it.

**Key results** (`consolidated/results/DYNAMIC_TOPSIS_RESULTS.md`, `sensitivity-analysis/RESULTS_SUMMARY.md`)
- 545 of 594 cities ranked; **Cambridge, MA is #1 in 2026, 2031, 2036 and 2041**, by small margins (closeness margin 0.003–0.015)
- Cambridge wins 60% of Dirichlet weight draws (α = 64), and is top 3 in 85%
- Backtests show the linear trend forecasts are less accurate than a no-change forecast, so forecasting is the model's main weakness

**Completed:** 11/2026

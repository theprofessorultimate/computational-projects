# Efficient frontier and CAPM portfolio optimization

**Question:** which mix of 50 large-cap U.S. stocks gives the best risk-adjusted return, and how much of each should a $100,000 portfolio buy?

**Methods**
- Daily log returns since 2020-01-01, annualized with 252 trading days
- Monte Carlo: 20,000 random long-only portfolios
- Efficient frontier: minimum variance for 100 target returns (SciPy SLSQP; weights sum to 1, no short selling)
- Maximum-Sharpe portfolio (risk-free rate 4%)
- CAPM version: β_i = Cov(R_i, R_m)/Var(R_m) against the S&P 500 (^GSPC), expected returns E[R_i] = R_f + β_i(E[R_m] − R_f), then the same optimization and a $100,000 allocation rounded to whole shares

**Languages / libraries:** Python 3 (Google Colab), yfinance, NumPy, pandas, SciPy, matplotlib. See `requirements.txt`.

**How to run:** open `efficient_frontier_capm.ipynb` in Jupyter or Colab and run all cells (the first cell installs yfinance; prices download live, so numbers change with the run date).

**Data:** Yahoo Finance adjusted closing prices via `yfinance` (downloaded at run time; nothing stored).

**Saved results:** the historical-mean section's saved output shows a max-Sharpe portfolio with expected return 36.5%, volatility 24.9% and Sharpe ratio 1.31, concentrated in VZ, HON, MRK, MA, TSLA and UNH. The CAPM cell has no saved output.

**Completed:** [TODO: Abhi to fill in]

# Financial Econometrics

| Subproject | What it does | Tools |
|---|---|---|
| [`econometrics-portfolio/`](econometrics-portfolio/) | Mean-variance efficient frontier and max-Sharpe portfolio for 50 stocks, with a CAPM (beta-based) version and a $100,000 allocation | Python, yfinance, SciPy |
| [`stock-screener/`](stock-screener/) | Screens ~300 S&P 500 stocks for a moderate-risk profile with walk-forward-validated return models, builds a 15-stock LP portfolio, and syncs results to Airtable | Python, XGBoost, Optuna, SciPy, pyairtable |

Each subfolder has its own README with run instructions. The stock screener needs an Airtable token in a local `.env` (template in `.env.example`) only if you want to sync; `--no-airtable` runs without one.

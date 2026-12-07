# Computational Projects

I'm a high school student interested in computational physics, applied mathematics, and quantitative modeling. I primarily prefer to use Python and JavaScript to explore problems across a few different fields, from simulating quantum systems to ranking U.S. cities and building financial models. This repository brings together projects I've worked on independently and with my team, along with the code, methods, and results behind them.

| Project | What it does | Languages / tools | Folder |
|---|---|---|---|
| HiMCM 2026 Dynamic TOPSIS | Ranks 545 U.S. cities for high schoolers over a 15-year period (2026–2041), recalculating entropy-based weights each year | Python, pandas, NumPy, SciPy, matplotlib | [01-himcm-dynamic-topsis](01-himcm-dynamic-topsis/) |
| Quantum walk simulation | Simulates a singlet-state, two-qubit quantum walk on a torus and tracks changes in entanglement entropy | Python, NumPy, SciPy, Qiskit | [02-quantum-information/qic](02-quantum-information/qic/) |
| Quantum Checkers | Browser-based simulation comparing four qubit measurement strategies, including a multi-armed bandit approach | JavaScript, HTML Canvas | [02-quantum-information/quantum-checkers](02-quantum-information/quantum-checkers/) |
| Efficient frontier & CAPM | Uses data from 50 stocks to construct maximum-Sharpe and CAPM portfolios under a $100,000 allocation | Python, yfinance, SciPy | [03-financial-econometrics/econometrics-portfolio](03-financial-econometrics/econometrics-portfolio/) |
| Stock screener | Uses machine learning and linear programming to screen S&P 500 stocks for a moderate-risk portfolio, with results synced to Airtable | Python, XGBoost, Optuna, SciPy, pyairtable | [03-financial-econometrics/stock-screener](03-financial-econometrics/stock-screener/) |
| Machine learning | Includes a decision-tree model for anime score classification and a linear regression model for predicting molecular energies using QM9 | Python, scikit-learn, RDKit | [04-machine-learning](04-machine-learning/) |

## How to navigate

- Each project folder contains its own `README.md` with an overview, methods, instructions for running the code, data sources, and results.
- Each project also includes a `requirements.txt` listing its dependencies.
- Large datasets, cached files, and trained models are excluded from the repository. Their sources and download instructions are documented in the relevant project README.
- No credentials are committed. The stock screener uses a local `.env` file for Airtable credentials; see `.env.example` for the required variables.

# Computational Projects

I'm a high school student who uses Python, and sometimes JavaScript, to model real-world questions: ranking cities with multi-criteria decision methods, simulating two-qubit quantum systems, building and validating portfolio and stock-screening models, and training supervised learning models on public datasets. These projects show how I work: build the data pipeline, test assumptions with sensitivity analysis and out-of-sample checks, and report limitations plainly. [TODO: Abhi to fill in any personal details, e.g. school or interests]

| Project | What it does | Languages / tools | Folder |
|---|---|---|---|
| HiMCM 2026 Dynamic TOPSIS | Ranks 545 U.S. cities for high schoolers, 2026–2041, with entropy weights recomputed each year | Python, pandas, NumPy, SciPy, matplotlib | [01-himcm-dynamic-topsis](01-himcm-dynamic-topsis/) |
| Quantum walk simulation | Simulates a singlet-state two-qubit walk on a torus and tracks entanglement entropy | Python, NumPy, SciPy, Qiskit | [02-quantum-information/qic](02-quantum-information/qic/) |
| Quantum Checkers | Browser simulation comparing four qubit-measurement strategies, including a bandit | JavaScript, HTML canvas | [02-quantum-information/quantum-checkers](02-quantum-information/quantum-checkers/) |
| Efficient frontier & CAPM | Builds max-Sharpe and CAPM portfolios from 50 stocks with a $100k allocation | Python, yfinance, SciPy | [03-financial-econometrics/econometrics-portfolio](03-financial-econometrics/econometrics-portfolio/) |
| Stock screener | Screens S&P 500 stocks for a moderate-risk profile, builds an LP portfolio, syncs to Airtable | Python, XGBoost, Optuna, SciPy, pyairtable | [03-financial-econometrics/stock-screener](03-financial-econometrics/stock-screener/) |
| Machine learning | Decision-tree anime-score tiers; linear regression of QM9 molecular energy | Python, scikit-learn, RDKit | [04-machine-learning](04-machine-learning/) |

## How to navigate
- Each folder has a short `README.md` (problem, methods, how to run, data, results, date) and a `requirements.txt`.
- Large datasets, caches and trained models are not committed; each README says where the data comes from.
- No credentials are stored. The stock screener reads Airtable keys from a local `.env` (see `.env.example`).

# Machine Learning

Two supervised-learning projects, exported from Google Colab notebooks.

| Script | Problem | Model |
|---|---|---|
| `anime_tier_classifier.py` | Predict an anime's MyAnimeList score tier (F/D/C/B/A/S) from its metadata | Decision tree classifier |
| `qm9_linear_regression.py` | Predict a molecule's internal energy at 0 K (U0) from RDKit descriptors of its SMILES string | Linear regression |

**Methods**
- *Anime tiers:* drops rows with no score, bins the score into 6 tiers, and engineers features: one-hot type/source/demographic/rating, top-15 studios, multi-hot genres and themes, licensor flag, producer count, and duration parsed to minutes. Popularity, members and favorites are left out to avoid leakage. Uses a stratified 80/20 split, a manual depth/leaf sweep, 5-fold `GridSearchCV`, accuracy, within-one-tier accuracy, a classification report, a confusion matrix, feature importances and a tree plot.
- *QM9:* computes 12 RDKit descriptors (molecular weight, logP, atom counts, rotatable bonds, TPSA, H-bond donors/acceptors, PEOE_VSA1–4); 11 of them are model features. Then standardizes, fits ordinary least squares, and reports coefficients, MAE, RMSE and R², with regression plots per feature and predicted vs actual.

**Languages / libraries:** Python 3, pandas, NumPy, scikit-learn, matplotlib, seaborn, Hugging Face `datasets`, RDKit. See `requirements.txt`.

**How to run:** these are Colab exports. They contain `!pip` lines, `display()` and `google.colab.userdata`, so run them in Google Colab, pasting the code into a notebook (or turn the `!pip` lines into `pip install -r requirements.txt` to run locally). Both read a Hugging Face token from Colab Secrets (`HFToken`); no token is stored in the code.

**Data:** Hugging Face datasets [`lyfesan/myanimelist-top-anime-dataset`](https://huggingface.co/datasets/lyfesan/myanimelist-top-anime-dataset) and [`HR-machine/QM9-Dataset`](https://huggingface.co/datasets/HR-machine/QM9-Dataset), downloaded at run time.

**Results:** no outputs are saved with these exports. [TODO: Abhi to fill in accuracy / R² if desired]

**Completed:** [TODO: Abhi to fill in]

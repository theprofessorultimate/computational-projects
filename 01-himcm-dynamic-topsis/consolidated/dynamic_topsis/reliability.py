"""City data-reliability classification and the comparison universe.

For each city and evaluation year: criteria available from forecasts / the trend model, imputed, unresolved;
the share of the year's TOTAL effective weight that rests on imputed values; and the largest imputation
uncertainty relative to the criterion's cross-city spread.

Classes (a city's class is the worst over the four years, so the same cities are ranked in every year):
* primary                     every criterion comes from an existing forecast or the existing trend model
* ranked_with_imputation      >= 1 imputed criterion, imputed weight share <= IMPUTED_WEIGHT_THRESHOLD
* not_ranked_excess_imputation imputed weight share above the threshold
* not_ranked_unresolved       >= 1 criterion has no defensible value, so the city cannot enter the common
                              decision matrix (scoring it on fewer criteria would not be comparable)
The threshold is chosen from 10/20/30% by analysis.threshold_comparison (see the report).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

THRESHOLD_CANDIDATES = [0.10, 0.20, 0.30]
IMPUTED_WEIGHT_THRESHOLD = 0.20   # chosen in analysis.threshold_comparison; documented in the report
RANKED = ("primary", "ranked_with_imputation")


def city_year_quality(T: pd.DataFrame, weights: dict, imputation_audit: pd.DataFrame) -> pd.DataFrame:
    sd = imputation_audit.drop_duplicates(["year", "feature"]).set_index(["year", "feature"]).cross_city_sd
    rows = []
    for (year, g), d in T.groupby(["year", "geo_id"]):
        w = weights[year].set_index("feature").effective_weight
        imp = d[d.provenance == "imputed"]
        rel = [u / sd[(year, f)] for f, u in zip(imp.feature, imp.uncertainty)] if len(imp) else []
        rows.append(dict(year=year, geo_id=g, n_criteria=len(d),
                         n_existing_forecast=int((d.provenance == "existing_forecast").sum()),
                         n_model_generated=int((d.provenance == "model_generated").sum()),
                         n_imputed=len(imp), n_unresolved=int((d.provenance == "unresolved").sum()),
                         pct_imputed=100 * len(imp) / len(d),
                         imputed_weight_share=float(w.reindex(imp.feature).sum()),
                         max_relative_imputation_uncertainty=max(rel) if rel else 0.0,
                         imputed_criteria=";".join(imp.feature),
                         unresolved_criteria=";".join(d[d.provenance == "unresolved"].feature)))
    return pd.DataFrame(rows)


def classify(q: pd.DataFrame, threshold: float = IMPUTED_WEIGHT_THRESHOLD) -> pd.DataFrame:
    """One row per city: class (worst over years) and the explanation."""
    agg = q.groupby("geo_id").agg(n_imputed=("n_imputed", "max"), n_unresolved=("n_unresolved", "max"),
                                  max_imputed_weight_share=("imputed_weight_share", "max"),
                                  imputed_criteria=("imputed_criteria", "first"), unresolved_criteria=("unresolved_criteria", "first"))
    cls = np.select([agg.n_unresolved > 0, agg.max_imputed_weight_share > threshold + 1e-12, agg.n_imputed > 0],
                    ["not_ranked_unresolved", "not_ranked_excess_imputation", "ranked_with_imputation"], "primary")
    agg["reliability_class"] = cls
    agg["explanation"] = [
        f"no defensible value for: {u}" if c == "not_ranked_unresolved" else
        f"imputed criteria carry up to {100 * s:.1f}% of the weight (> {100 * threshold:.0f}%): {i}" if c == "not_ranked_excess_imputation" else
        f"imputed (<= {100 * threshold:.0f}% of weight): {i}" if c == "ranked_with_imputation" else
        "all criteria from existing forecasts or the existing trend model"
        for c, u, s, i in zip(cls, agg.unresolved_criteria, agg.max_imputed_weight_share, agg.imputed_criteria)]
    return agg.reset_index()


def universe(classes: pd.DataFrame, which=RANKED) -> list[str]:
    return sorted(classes[classes.reliability_class.isin(which)].geo_id)

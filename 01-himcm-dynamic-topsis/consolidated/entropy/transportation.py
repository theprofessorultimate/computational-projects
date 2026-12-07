"""Urban structure and transportation entropy weights (time-varying), from urban project (12_entropy.py, 16_dynamic_topsis_weights.py, 21_fit_topsis_weight_curves.py).

Method: SHARED-COHORT weights + LOOCV weight-vs-time functions (see methods.py / time_functions.py).
Criteria and directions are those of 12_entropy.py / 16_dynamic_topsis_weights.py for "Transportation";
the city cohort is shared with the other three urban categories, as in the original.

    from entropy import transportation
    w = transportation.entropy_weights(master)                        # balanced_2010_2024 cohort
    w2 = transportation.entropy_weights(master, "annual_complete_case")
    functions, comparison, fitted = transportation.weight_functions(w)
    transportation.weights_at(functions, 2020)
"""
from . import methods, time_functions

SUBCATEGORY = "Transportation"
FEATURES = {f: d for f, (c, d) in methods.URBAN_CRITERIA.items() if c == SUBCATEGORY}
SOURCE = "urban project (12_entropy.py, 16_dynamic_topsis_weights.py, 21_fit_topsis_weight_curves.py)"


def entropy_weights(master, sample_mode="balanced_2010_2024"):
    """Year-by-year entropy weights (standard long table), 2010-2024."""
    return methods.shared_cohort_entropy_weights(master, SUBCATEGORY, sample_mode)


def weight_functions(weights):
    """(functions, candidate comparison, renormalized fitted weights) via the LOOCV procedure."""
    return time_functions.fit_loocv(weights[weights.sample_mode == "balanced_2010_2024"])


def weights_at(functions, year, allow_extrapolation=False):
    """Weight vector for `year` from the fitted functions; refuses to extrapolate by default."""
    return time_functions.weights_at(functions, year, allow_extrapolation)


def entropy_curves(master):
    """Descriptive binned entropy (not weights): 12_entropy.py fixed-quintile curves on the shared cohort and the 12_entropy_2024.py snapshot."""
    import pandas as pd
    parts = [methods.binned_entropy_curves(master, SUBCATEGORY), methods.snapshot_entropy(master, SUBCATEGORY, 2024)]
    return pd.concat([p for p in parts if len(p)], ignore_index=True)

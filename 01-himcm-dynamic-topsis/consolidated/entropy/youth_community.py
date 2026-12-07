"""Youth community and activities entropy weights (time-varying), from urban project (12_entropy.py, 16_dynamic_topsis_weights.py, 21_fit_topsis_weight_curves.py).

Method: SHARED-COHORT weights + LOOCV weight-vs-time functions (see methods.py / time_functions.py).
Criteria and directions are those of 12_entropy.py / 16_dynamic_topsis_weights.py for "Youth";
the city cohort is shared with the other three urban categories, as in the original.

high-school enrollment enters as enrollment per 1,000 residents (computed from the master).

    from entropy import youth_community
    w = youth_community.entropy_weights(master)                        # balanced_2010_2024 cohort
    w2 = youth_community.entropy_weights(master, "annual_complete_case")
    functions, comparison, fitted = youth_community.weight_functions(w)
    youth_community.weights_at(functions, 2020)
"""
from . import methods, time_functions

SUBCATEGORY = "Youth"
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
    """Descriptive binned entropy (not weights): 12_entropy.py curves, 12_entropy_2024.py snapshot, and the 15_historical_youth_sports.py four-wave curve."""
    import pandas as pd
    parts = [methods.binned_entropy_curves(master, SUBCATEGORY), methods.snapshot_entropy(master, SUBCATEGORY, 2024),
             methods.youth_sports_wave_curve(master)]
    return pd.concat([p for p in parts if len(p)], ignore_index=True)

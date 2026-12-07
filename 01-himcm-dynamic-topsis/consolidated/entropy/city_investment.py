"""City investment entropy weights (time-varying), from urban project (12_entropy.py, 16_dynamic_topsis_weights.py, 21_fit_topsis_weight_curves.py).

Method: SHARED-COHORT weights + LOOCV weight-vs-time functions (see methods.py / time_functions.py).
Criteria and directions are those of 12_entropy.py / 16_dynamic_topsis_weights.py for "City investment";
the city cohort is shared with the other three urban categories, as in the original.

The 14_investment_entropy.py curves (zeros as their own bin, and zeros treated as missing) are
in entropy_curves().

    from entropy import city_investment
    w = city_investment.entropy_weights(master)                        # balanced_2010_2024 cohort
    w2 = city_investment.entropy_weights(master, "annual_complete_case")
    functions, comparison, fitted = city_investment.weight_functions(w)
    city_investment.weights_at(functions, 2020)
"""
from . import methods, time_functions

SUBCATEGORY = "City investment"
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
    """Descriptive binned entropy (not weights): 12_entropy.py curves, 12_entropy_2024.py snapshot, and the 14_investment_entropy.py zero-bin curves (both zero modes)."""
    import pandas as pd
    parts = [methods.binned_entropy_curves(master, SUBCATEGORY), methods.snapshot_entropy(master, SUBCATEGORY, 2024),
             methods.investment_zero_bin_curves(master, "zeros_as_reported"),
             methods.investment_zero_bin_curves(master, "zeros_missing")]
    return pd.concat([p for p in parts if len(p)], ignore_index=True)

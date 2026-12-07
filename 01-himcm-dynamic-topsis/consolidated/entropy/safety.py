"""Personal safety and community stability entropy weights (time-varying), from abhi-entropy.

Method: WINDOW cohort + AICc weight-vs-time functions (see methods.py / time_functions.py).
Features and directions are the notebook's key Personal Safety and Community Stability features (FEATURES table, cell 32), in its
priority order.

    from entropy import safety
    w = safety.entropy_weights(master)            # one row per year x feature
    functions, comparison, fitted = safety.weight_functions(w)
    safety.weights_at(functions, 2020)            # weight vector for one year (sums to 1)
"""
from . import methods, time_functions

SUBCATEGORY = "Personal Safety and Community Stability"
FEATURES = {
    "saf_violent_crime_per100k": "COST",
    "saf_property_crime_per100k": "COST",
    "saf_traffic_fatalities_per100k": "COST",
    "saf_owner_occupied_pct": "BENEFIT",
    "saf_same_house_1yr_pct": "BENEFIT",
    "saf_vacancy_pct": "COST",
}
SOURCE = "abhi-entropy/abhi_entropy_weights.ipynb (cells 32, 38-50, 56-68)"


def cohort(master):
    """Selected features, window and complete-case cities (dict)."""
    return methods.window_cohort(master, list(FEATURES))


def entropy_weights(master, start=None, end=None, cities=None):
    """Year-by-year entropy weights (standard long table). Defaults reproduce the notebook's window
    and cohort; pass start/end/cities to compute other years (e.g. new data years)."""
    return methods.window_entropy_weights(master, SUBCATEGORY, FEATURES, start=start, end=end, cities=cities)


def weight_functions(weights):
    """(functions, candidate comparison, renormalized fitted weights) via the AICc procedure."""
    return time_functions.fit_aicc(weights)


def weights_at(functions, year, allow_extrapolation=False):
    """Weight vector for `year` from the fitted functions; refuses to extrapolate by default."""
    return time_functions.weights_at(functions, year, allow_extrapolation)

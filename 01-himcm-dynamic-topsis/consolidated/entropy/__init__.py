"""Consolidated time-varying entropy weights: one module per subcategory, shared math in core.py.

Each subcategory module exposes the same interface:
    entropy_weights(master, ...)  -> long table: subcategory, method, sample_mode, year, feature,
                                     direction, n_cities, min_value, max_value, constant, entropy,
                                     divergence, weight   (weights sum to 1 within subcategory-year)
    weight_functions(weights)     -> (functions, candidate comparison, renormalized fitted weights)
    weights_at(functions, year)   -> pd.Series of weights for one year (sums to 1)
Urban subcategories also have entropy_curves(master) (descriptive binned entropy, not weights).
"""
from . import (city_investment, economic, education, environmental, healthcare, safety, transportation,
               youth_community)

SUBCATEGORIES = {
    "economic": economic, "healthcare": healthcare, "education": education, "safety": safety,
    "environmental": environmental, "youth_community": youth_community, "transportation": transportation,
    "city_investment": city_investment,
}

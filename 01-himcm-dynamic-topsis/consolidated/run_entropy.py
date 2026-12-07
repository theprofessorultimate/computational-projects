#!/usr/bin/env python3
"""Compute every subcategory's time-varying entropy weights from the master dataset.

    python consolidated/run_entropy.py

Writes to consolidated/outputs/:
  entropy_weights_by_year.csv  yearly entropy, divergence and weight per subcategory x feature
                               (urban subcategories: both sample modes)
  weight_functions.csv         selected weight-vs-time function per feature (parameters as JSON)
  fitted_weights_by_year.csv   renormalized fitted weights next to the observed yearly weights
  entropy_curves.csv           descriptive binned entropy curves (urban scripts 12/12_2024/14/15)
                               plus category-mean Shannon entropy (script 17)
No TOPSIS scores or rankings are computed.
"""
from __future__ import annotations

import pandas as pd

from common import OUTPUTS, load_master, rel
from entropy import SUBCATEGORIES, methods


def run(master=None):
    master = load_master() if master is None else master
    weights, functions, fitted, curves = [], [], [], []
    for name, mod in SUBCATEGORIES.items():
        if hasattr(mod, "entropy_curves"):
            w = pd.concat([mod.entropy_weights(master, "balanced_2010_2024"),
                           mod.entropy_weights(master, "annual_complete_case")], ignore_index=True)
            curves.append(mod.entropy_curves(master))
            cat = methods.category_entropy(w)
            curves.append(pd.DataFrame(dict(curve="category_mean_value_share_entropy", subcategory=cat.subcategory,
                                            feature="(category mean)", mode=cat.sample_mode, year=cat.year,
                                            entropy_normalized=cat.shannon_entropy_normalized, cities=cat.cities)))
        else:
            w = mod.entropy_weights(master)
        f, _, fw = mod.weight_functions(w)
        weights.append(w); functions.append(f); fitted.append(fw)
        print(f"{name:16s} {w.feature.nunique()} features, years {w.year.min()}-{w.year.max()}, "
              f"cities {w.n_cities.min()}-{w.n_cities.max()}; models {f.model.value_counts().to_dict()}")
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    out = dict(entropy_weights_by_year=pd.concat(weights, ignore_index=True),
               weight_functions=pd.concat(functions, ignore_index=True),
               fitted_weights_by_year=pd.concat(fitted, ignore_index=True),
               entropy_curves=pd.concat(curves, ignore_index=True))
    for k, df in out.items():
        df.to_csv(OUTPUTS / f"{k}.csv", index=False)
        print("wrote", rel(OUTPUTS / f"{k}.csv"), len(df), "rows")
    return out


if __name__ == "__main__":
    run()

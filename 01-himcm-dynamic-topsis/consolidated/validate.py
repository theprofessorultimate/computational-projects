#!/usr/bin/env python3
"""Validation checks for the master dataset and the entropy outputs.

    python consolidated/validate.py        # exit code 0 only if every check passes

Every check re-reads the original source files independently of build_master_dataset.py.
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from common import ABHI, DATA, KEY, OUTPUTS, URBAN, load_master, normalize_geoid

UC = URBAN / "data" / "clean"


def validate_master(master: pd.DataFrame) -> list[tuple[str, bool, str]]:
    out = []
    xw = pd.read_csv(ABHI / "data/clean/geo_crosswalk.csv", dtype=str)
    out.append(("GEO_ID is text of exactly 7 digits", bool(master.GEO_ID.map(type).eq(str).all()
                                                          and master.GEO_ID.str.fullmatch(r"\d{7}").all()), ""))
    lead = int(xw.geo_id.str.startswith("0").sum())
    out.append(("leading zeros preserved", int(master.loc[master.GEO_ID.str.startswith("0"), "GEO_ID"].nunique()) == lead,
                f"{lead} crosswalk cities start with 0"))
    out.append(("one row per (GEO_ID, year)", not master.duplicated(KEY).any(), f"{len(master)} rows"))
    out.append(("no city dropped: every crosswalk city present", set(xw.geo_id) == set(master.GEO_ID),
                f"{master.GEO_ID.nunique()} GEO_IDs"))

    # Every source value appears unchanged, and nothing was added (non-missing counts match).
    sources = [(ABHI / "data/clean/panel_long.csv.gz", "value")] + \
              [(UC / f, "value") for f in ("historical_acs_panel.csv", "historical_air_quality_panel.csv",
                                          "historical_climate_panel.csv", "historical_fars_panel.csv",
                                          "historical_investment_panel.csv", "historical_youth_sports_panel.csv")]
    m = master.set_index(KEY)
    total, bad, expected = 0, 0, {}
    for path, vcol in sources:
        d = pd.read_csv(path, dtype={"geo_id": str, "flag": str})
        d["GEO_ID"] = normalize_geoid(d.geo_id)
        for f, g in d.groupby("feature"):
            got = m[f].reindex(pd.MultiIndex.from_arrays([g.GEO_ID, g.year.astype(int)])).to_numpy(dtype=float)
            total += len(g)
            bad += int((~np.isclose(got, g[vcol].to_numpy(dtype=float), rtol=0, atol=0)).sum())
            expected[f] = max(expected.get(f, 0), len(g))   # population appears in two sources (identical)
    out.append(("every source value present and unchanged", bad == 0, f"{total} source values, {bad} mismatches"))
    nn = master[list(expected)].notna().sum()
    out.append(("missingness preserved (non-missing counts equal source counts)",
                bool((nn == pd.Series(expected)).all()), f"{len(expected)} variables"))

    dd = pd.read_csv(DATA / "data_dictionary.csv")
    out.append(("data dictionary covers every column", set(dd.variable) == set(master.columns), ""))
    inv = pd.read_csv(DATA / "source_inventory.csv")
    out.append(("every structured source file accounted for", not (inv.decision == "UNREVIEWED").any(), f"{int(inv.files.sum())} files"))
    return out


def validate_entropy(outputs: dict | None = None) -> list[tuple[str, bool, str]]:
    if outputs is None:
        outputs = {k: pd.read_csv(OUTPUTS / f"{k}.csv") for k in
                   ("entropy_weights_by_year", "weight_functions", "fitted_weights_by_year", "entropy_curves")}
    w = outputs["entropy_weights_by_year"]
    out = []
    g = w.groupby(["subcategory", "sample_mode", "year"]).weight
    out.append(("all eight subcategories have yearly weights", w.subcategory.nunique() == 8, str(sorted(w.subcategory.unique()))))
    out.append(("weights non-negative", bool((w.weight >= 0).all()), ""))
    out.append(("weights sum to 1 within subcategory-mode-year", bool(np.allclose(g.sum(), 1, atol=1e-12)), f"{g.ngroups} groups"))
    out.append(("entropy in [0, 1] and divergence = 1 - entropy",
                bool(w.entropy.between(-1e-12, 1 + 1e-12).all() and np.allclose(w.divergence, 1 - w.entropy)), ""))
    yrs = w.groupby(["subcategory", "sample_mode"]).year.agg(lambda s: sorted(s.unique()))
    contiguous = all(v == list(range(v[0], v[-1] + 1)) for v in yrs)
    out.append(("each subcategory's years are contiguous", contiguous, "; ".join(f"{k[0]}: {v[0]}-{v[-1]}" for k, v in yrs.items())))
    f = outputs["fitted_weights_by_year"]
    fg = f.groupby(["subcategory", "year"]).fitted_weight
    out.append(("fitted weights non-negative and sum to 1", bool((f.fitted_weight >= 0).all() and np.allclose(fg.sum(), 1)), ""))
    out.append(("one function per subcategory feature",
                len(outputs["weight_functions"]) == w[["subcategory", "feature"]].drop_duplicates().shape[0], ""))
    c = outputs["entropy_curves"]
    out.append(("binned entropy curves in [0, 1]", bool(c.entropy_normalized.between(0, 1 + 1e-12).all()), f"{len(c)} rows"))
    return out


def report(checks) -> bool:
    for name, ok, detail in checks:
        print(("PASS " if ok else "FAIL ") + name + (f" ({detail})" if detail else ""))
    return all(ok for _, ok, _ in checks)


if __name__ == "__main__":
    ok = report(validate_master(load_master()))
    ok = report(validate_entropy()) and ok
    print("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED")
    sys.exit(0 if ok else 1)

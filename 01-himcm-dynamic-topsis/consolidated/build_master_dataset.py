#!/usr/bin/env python3
"""Build consolidated/data/master_dataset.csv from abhi-entropy/ and the urban project folder.

    python consolidated/build_master_dataset.py

Structure: one row per (GEO_ID, year). Every city-level source in the two folders is an annual
panel (2010-2025), so a GEO_ID-only table would need year-suffixed copies of each variable; the
(GEO_ID, year) panel keeps every observation once and is what the entropy functions consume.
Time-invariant city attributes (crosswalk) are repeated on each of a city's rows.

Rules: GEO_IDs stay 7-character strings; joins are full outer on (GEO_ID, year) with
validate="one_to_one"; no imputation, averaging, or complete-case filtering; source files are only
read. Also writes data/data_dictionary.csv and data/source_inventory.csv.
"""
from __future__ import annotations

import fnmatch
import sys

import numpy as np
import pandas as pd

from common import ABHI, DATA, KEY, MASTER, ROOT, URBAN, normalize_geoid, rel

UC = URBAN / "data" / "clean"

# Abhi panel features whose per-value flag varies between cities (kept as <feature>__flag).
FLAG_FEATURES = ["edu_pupil_teacher_ratio", "hlt_primary_care_per100k", "hlt_dentists_per100k",
                 "hlt_mental_health_providers_per100k", "hlt_preventable_hosp_stays", "hlt_premature_death_ypll"]
URBAN_PANELS = ["historical_acs_panel.csv", "historical_air_quality_panel.csv", "historical_climate_panel.csv",
                "historical_fars_panel.csv", "historical_investment_panel.csv", "historical_youth_sports_panel.csv"]
SPORTS_EXTRA = {"numerator": "yth_sports_participant_entries", "denominator": "yth_sports_high_school_enrollment",
                "matched_high_schools": "yth_sports_matched_high_schools"}
SPORTS_COVERAGE = ["historical_high_schools_found", "historical_high_schools_valid", "historical_high_school_enrollment",
                   "current_2024_high_schools", "current_school_match_share", "missing_or_invalid_schools"]
CROSSWALK_COLS = {"name": "place_name", "state": "state_abbr", "state_fips": "state_fips", "county_fips": "county_fips",
                  "county_pop_share": "county_pop_share", "n_counties": "n_counties", "all_counties": "all_counties",
                  "cbsa_code": "cbsa_code", "cbsa_title": "cbsa_title", "cbsa_type": "cbsa_type", "FUNCSTAT": "funcstat"}


def long_to_wide(df: pd.DataFrame, source: str) -> pd.DataFrame:
    df = df.assign(GEO_ID=normalize_geoid(df.geo_id), year=pd.to_numeric(df.year).astype(int))
    dup = df.duplicated(["GEO_ID", "year", "feature"])
    if dup.any():
        raise SystemExit(f"{source}: {int(dup.sum())} duplicate city-year-feature rows; investigate before merging")
    return df.pivot(index=KEY, columns="feature", values="value")


def build():
    checks = []

    # --- City universe: the two folders' crosswalks must agree -----------------------------------
    xa = pd.read_csv(ABHI / "data/clean/geo_crosswalk.csv", dtype=str)
    xu = pd.read_csv(UC / "geo_crosswalk.csv", dtype=str)
    checks.append(("crosswalks identical in both folders", xa.equals(xu), f"{len(xa)} cities"))
    xa["GEO_ID"] = normalize_geoid(xa.geo_id)
    if xa.GEO_ID.duplicated().any() or not xa.GEO_ID.str.fullmatch(r"\d{7}").all():
        raise SystemExit("crosswalk GEO_IDs are not unique 7-digit strings")
    universe = set(xa.GEO_ID)

    # --- abhi-entropy panel (economic, healthcare, education, safety + population) ---------------
    pl = pd.read_csv(ABHI / "data/clean/panel_long.csv.gz", dtype={"geo_id": str, "flag": str})
    abhi = long_to_wide(pl, "panel_long")
    flags = (pl.assign(GEO_ID=normalize_geoid(pl.geo_id))[pl.feature.isin(FLAG_FEATURES)]
             .pivot(index=KEY, columns="feature", values="flag").add_suffix("__flag"))
    abhi = abhi.join(flags, how="left", validate="one_to_one")

    # --- urban panels --------------------------------------------------------------------------
    parts, urban_long = [], []
    for name in URBAN_PANELS:
        d = pd.read_csv(UC / name, dtype={"geo_id": str})
        urban_long.append(d[["year", "geo_id", "feature", "value"]])
        parts.append(long_to_wide(d, name))
        if name == "historical_youth_sports_panel.csv":
            d = d.assign(GEO_ID=normalize_geoid(d.geo_id))
            parts.append(d.set_index(KEY)[list(SPORTS_EXTRA)].rename(columns=SPORTS_EXTRA))
    cov = pd.read_csv(URBAN / "outputs/historical_youth_sports_coverage.csv", dtype={"geo_id": str})
    cov = cov.assign(GEO_ID=normalize_geoid(cov.geo_id)).set_index(KEY)[SPORTS_COVERAGE].add_prefix("yth_sports_cov_")
    if cov.index.duplicated().any():
        raise SystemExit("youth sports coverage has duplicate city-waves")
    parts.append(cov)

    urban = parts[0]
    for p in parts[1:]:
        urban = urban.join(p, how="outer", validate="one_to_one")

    # population is in both folders' ACS panels: identical -> keep one column.
    both = abhi[["population"]].rename(columns={"population": "population_a"}).join(
        urban[["population"]].rename(columns={"population": "population_u"}), how="outer")
    same_pop = bool(((both.population_a - both.population_u).abs().fillna(0) == 0).all()
                    and both.population_a.notna().equals(both.population_u.notna()))
    checks.append(("population identical in both folders' ACS panels (one column kept)", same_pop, f"{len(both)} city-years"))
    urban = urban.drop(columns="population")
    overlap = set(abhi.columns) & set(urban.columns)
    if overlap:
        raise SystemExit(f"unexpected overlapping variable names: {overlap}")

    n_before = len(set(abhi.index) | set(urban.index))
    panel = abhi.join(urban, how="outer", validate="one_to_one").reset_index()
    checks.append(("full outer join kept every source (GEO_ID, year)", len(panel) == n_before, f"{len(panel)} rows"))

    # --- static attributes ------------------------------------------------------------------------
    static = xa[["GEO_ID"] + list(CROSSWALK_COLS)].rename(columns=CROSSWALK_COLS)
    outside = sorted(set(panel.GEO_ID) - universe)
    checks.append(("every panel GEO_ID is in the 594-city crosswalk", not outside, f"outside: {outside[:5]}"))
    master = panel.merge(static, on="GEO_ID", how="outer", validate="many_to_one")
    checks.append(("no row explosion from static join", len(master) == len(panel), f"{len(master)} rows"))
    pop24 = master.loc[master.year == 2024].set_index("GEO_ID").population
    xpop = xa.set_index("GEO_ID").population.astype(float)
    checks.append(("crosswalk population equals 2024 population column (not repeated)",
                   bool((pop24.reindex(xpop.index) == xpop).all()), ""))

    # Order: keys, city attributes, then variables grouped by subcategory prefix.
    order = ["eco_", "edu_", "hlt_", "saf_", "clm_", "trn_", "yth_", "inv_"]
    feats = sorted([c for c in master.columns if c not in KEY + list(CROSSWALK_COLS.values())],
                   key=lambda c: (next((i for i, p in enumerate(order) if c.startswith(p)), -1), c))
    master = master[KEY + list(CROSSWALK_COLS.values()) + feats].sort_values(KEY).reset_index(drop=True)
    master["year"] = master.year.astype(int)

    # --- files that repeat data already merged: verify, do not merge twice -------------------------
    checks += verify_duplicates(master, pl, pd.concat(urban_long))

    DATA.mkdir(parents=True, exist_ok=True)
    master.to_csv(MASTER, index=False)
    dictionary(master, pl).to_csv(DATA / "data_dictionary.csv", index=False)
    inventory().to_csv(DATA / "source_inventory.csv", index=False)
    for name, ok, detail in checks:
        print(("PASS " if ok else "FAIL ") + name + (f" ({detail})" if detail else ""))
    print(f"master: {len(master)} rows, {master.GEO_ID.nunique()} GEO_IDs, {master.shape[1]} columns, "
          f"{MASTER.stat().st_size / 1e6:.1f} MB -> {rel(MASTER)}")
    return all(ok for _, ok, _ in checks)


def verify_duplicates(master, pl, ulong):
    out = []
    m = master.set_index(KEY)
    for f in ("transport.csv", "youth.csv"):
        t = pd.read_csv(UC / f, dtype={"geo_id": str})
        t["GEO_ID"] = normalize_geoid(t.geo_id)
        t = t.set_index("GEO_ID").drop(columns="geo_id")
        got = m.xs(2024, level="year").loc[t.index, t.columns]
        out.append((f"urban {f} = 2024 rows of the ACS panel (not merged again)", bool((got - t).abs().max().max() == 0), ""))
    hp = pd.read_csv(UC / "historical_panel.csv", dtype={"geo_id": str})
    k = ["year", "geo_id", "feature"]
    j = hp.merge(ulong, on=k, how="outer", suffixes=("_h", "_p"), indicator=True)
    out.append(("urban historical_panel.csv = union of its six panels (not merged again)",
                bool((j._merge == "both").all() and (j.value_h - j.value_p).abs().max() <= 1e-9), f"{len(hp)} rows"))
    for sub in ("economic", "healthcare", "education", "safety"):
        cp = pd.read_csv(ABHI / f"data/clean/city_panel_{sub}.csv", dtype={"geo_id": str})
        cols = [c for c in cp.columns if c not in ("geo_id", "city", "state", "year")]
        got = m.loc[list(zip(normalize_geoid(cp.geo_id), cp.year)), cols].to_numpy()
        out.append((f"abhi city_panel_{sub}.csv is a subset of panel_long (not merged again)",
                    bool(np.array_equal(got, cp[cols].to_numpy())), f"{len(cp)} rows"))
    dt = pd.read_csv(UC / "dynamic_topsis_normalized_panel.csv", dtype={"geo_id": str},
                     usecols=["year", "geo_id", "feature", "raw_value"]).drop_duplicates(["year", "geo_id", "feature"])
    direct = dt[dt.feature.isin(master.columns)]
    vals = m[list(direct.feature.unique())].stack()
    vals.index = vals.index.set_names(["GEO_ID", "year", "feature"])
    jj = direct.assign(GEO_ID=normalize_geoid(direct.geo_id)).merge(vals.rename("v").reset_index(), on=["GEO_ID", "year", "feature"], how="left")
    out.append(("urban dynamic_topsis_normalized_panel raw_value matches master (normalized values not merged)",
                bool(np.allclose(jj.raw_value, jj.v, rtol=0, atol=1e-9)), f"{len(jj)} values"))
    return out


# ------------------------------------------------------------------------------------------------
# Data dictionary
# ------------------------------------------------------------------------------------------------
# Definitions copied from the urban scripts that create these variables.
URBAN_DEFS = {
    "clm_annual_mean_temp_c": ("°C", "Annual mean temperature; TAVG or paired TMAX/TMIN daily mean (NOAA GHCNd, nearest station <=50 km)", "13_historical_climate.py"),
    "clm_annual_mean_tmax_c": ("°C", "Annual mean daily maximum temperature; mean quality-screened TMAX on observed days", "13_historical_climate.py"),
    "clm_annual_mean_tmin_c": ("°C", "Annual mean daily minimum temperature; mean quality-screened TMIN on observed days", "13_historical_climate.py"),
    "clm_annual_mean_precip_mm_day": ("mm/day", "Annual mean daily precipitation on observed days; not an annual total", "13_historical_climate.py"),
    "clm_wet_day_share_pct": ("percent", "100 * observed days with PRCP >= 1 mm / days with valid PRCP", "13_historical_climate.py"),
    "trn_traffic_fatalities_per_100k": ("per 100,000 residents", "100000 * FARS fatalities in crashes inside the place (calendar year) / ACS total population", "11_historical_fars.py"),
    "trn_youth_fatalities_per_100k_15_19": ("per 100,000 residents aged 15-19", "100000 * fatal persons aged 15-19 in crashes inside the place / ACS population aged 15-19", "11_historical_fars.py"),
    "yth_sports_team_entries_per_enrollment": ("entries per enrolled student", "CRDC sports participant entries / high-school enrollment over the city's matched campuses (four-wave approximate series)", "15_historical_youth_sports.py"),
    "yth_sports_participant_entries": ("entries", "Numerator of yth_sports_team_entries_per_enrollment (CRDC participant entries)", "15_historical_youth_sports.py"),
    "yth_sports_high_school_enrollment": ("students", "Denominator of yth_sports_team_entries_per_enrollment (CRDC high-school enrollment)", "15_historical_youth_sports.py"),
    "yth_sports_matched_high_schools": ("schools", "Campuses matched to the city through the 2024 CCD school-to-place crosswalk", "15_historical_youth_sports.py"),
}
COVERAGE_DEF = "CRDC campus-matching coverage for the youth sports measure (urban outputs/historical_youth_sports_coverage.csv)"


def dictionary(master: pd.DataFrame, pl: pd.DataFrame) -> pd.DataFrame:
    add = pd.read_csv(ABHI / "outputs/data_dictionary.csv").set_index("feature")
    udict = pd.concat([pd.read_csv(UC / "transport_dictionary.csv"), pd.read_csv(UC / "youth_dictionary.csv")]).set_index("feature")
    rows = []
    for c in master.columns:
        s = master[c]
        has = s.notna()
        cities = master.loc[has, "GEO_ID"].nunique()
        yrs = master.loc[has, "year"]
        coverage = f"{cities} cities; years {yrs.min()}-{yrs.max()}" if has.any() else "none"
        r = dict(variable=c, subcategory="", source_file="", original_name=c, units="", definition="",
                 coverage=coverage, non_missing=int(has.sum()), missing=int((~has).sum()), transformation="none (value copied)")
        if c in KEY:
            r.update(subcategory="key", source_file="all sources", definition="GEO_ID: 7-character Census place GEOID (text); year: data/release year label")
        elif c in CROSSWALK_COLS.values():
            orig = next(k for k, v in CROSSWALK_COLS.items() if v == c)
            r.update(subcategory="city attribute", source_file=rel(ABHI / "data/clean/geo_crosswalk.csv"), original_name=orig,
                     definition="time-invariant crosswalk attribute (identical file in both folders), repeated on each year row",
                     transformation="renamed" if orig != c else "none")
        elif c.endswith("__flag"):
            r.update(subcategory="flag", source_file=rel(ABHI / "data/clean/panel_long.csv.gz"), original_name="flag",
                     definition=f"per-value mapping flag for {c[:-6]} (e.g. county-inherited; multi-county)", transformation="long flag column pivoted")
        elif c in add.index or c == "population":
            m = add.loc[c] if c in add.index else None
            r.update(subcategory=m.subcategory if m is not None else "context (both folders)",
                     source_file=rel(ABHI / "data/clean/panel_long.csv.gz"),
                     units=m.unit if m is not None else "persons",
                     definition=(f"{m.definition_and_rationale} Source: {m.source} [{m.table_or_endpoint}]; {m.mapping_method}; derivation: {m.derivation}"
                                 if m is not None else "ACS 5-year total population (B01003); identical in urban historical_acs_panel.csv"),
                     transformation="long panel pivoted to columns")
        elif c in udict.index:
            m = udict.loc[c]
            r.update(subcategory={"transport": "Transportation", "youth": "Youth"}[m.category], source_file=rel(UC / "historical_acs_panel.csv"),
                     units=m.unit, definition=f"{m.definition}; {m.source}, inputs {m.inputs}", transformation="long panel pivoted to columns")
        elif c in URBAN_DEFS:
            u, d, script = URBAN_DEFS[c]
            src = {"13_": "historical_climate_panel.csv", "11_": "historical_fars_panel.csv", "15_": "historical_youth_sports_panel.csv"}[script[:3]]
            r.update(subcategory={"clm": "Environment", "trn": "Transportation", "yth": "Youth"}[c[:3]], source_file=rel(UC / src),
                     units=u, definition=f"{d} (defined in {script})",
                     original_name=next((k for k, v in SPORTS_EXTRA.items() if v == c), c),
                     transformation="renamed from panel column" if c in SPORTS_EXTRA.values() else "long panel pivoted to columns")
        elif c.startswith("yth_sports_cov_"):
            r.update(subcategory="Youth", source_file=rel(URBAN / "outputs/historical_youth_sports_coverage.csv"),
                     original_name=c.replace("yth_sports_cov_", ""), definition=COVERAGE_DEF, transformation="prefixed yth_sports_cov_")
        elif c.startswith("clm_air_"):
            r.update(subcategory="Environment", source_file=rel(UC / "historical_air_quality_panel.csv"),
                     units="not recorded in the source folders",
                     definition="EPA Air Quality Trends statistic for the city's CBSA (metro value repeated for every city in the CBSA); see outputs/air_quality_trends_import_note.md",
                     transformation="long panel pivoted to columns")
        elif c.startswith("inv_"):
            r.update(subcategory="City investment", source_file=rel(UC / "historical_investment_panel.csv"), units="2024 USD per resident",
                     definition="Willamette Government Finance Database municipal spending per resident, CPI-U deflated to 2024 dollars (14_investment_entropy.py)",
                     transformation="long panel pivoted to columns")
        else:
            raise SystemExit(f"no dictionary entry for {c}")
        rows.append(r)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------
# Source inventory: every structured file in the two folders and what happened to it
# ------------------------------------------------------------------------------------------------
STRUCT = (".csv", ".csv.gz", ".xlsx", ".xls", ".json", ".jsonl", ".parquet", ".tsv")
DECISIONS = [  # (glob relative to repo root, decision, reason) - first match wins
    ("abhi-entropy/data/clean/panel_long.csv.gz", "merged", "economic, healthcare, education, safety panel + population + per-value flags"),
    ("abhi-entropy/data/clean/geo_crosswalk.csv", "merged", "city attributes; identical to the urban copy"),
    ("abhi-entropy/data/clean/city_panel_*.csv", "verified duplicate", "complete-case subsets of panel_long (checked)"),
    ("abhi-entropy/outputs/city_panel_*.csv", "verified duplicate", "copies of data/clean/city_panel_*"),
    ("abhi-entropy/data/clean/place_county_parts.csv", "not merged", "several rows per GEO_ID (one per county part); summarized in crosswalk columns n_counties/all_counties"),
    ("abhi-entropy/data/clean/_interim/*", "not merged", "gitignored local intermediates; results already in panel_long"),
    ("abhi-entropy/data/raw/*", "not merged", "gitignored raw download cache; results already in panel_long"),
    ("abhi-entropy/outputs/provenance.csv", "not merged", "per-value lineage of panel_long (same values)"),
    ("abhi-entropy/outputs/data_dictionary.csv", "used", "definitions/units for the data dictionary"),
    ("abhi-entropy/outputs/fbi_nonreporting_agency_years.csv", "not merged", "police-agency-year records, not city-level"),
    ("abhi-entropy/outputs/*", "not merged", "entropy weights, fits, coverage, QA and bibliography outputs (not city variables)"),
    ("*/data/clean/historical_*_panel.csv", "merged", "urban city-year panel"),
    ("*/data/clean/historical_panel.csv", "verified duplicate", "union of the six urban panels (checked)"),
    ("*/data/clean/transport.csv", "verified duplicate", "2024 rows of historical_acs_panel (checked)"),
    ("*/data/clean/youth.csv", "verified duplicate", "2024 rows of historical_acs_panel (checked)"),
    ("*/data/clean/geo_crosswalk.csv", "verified duplicate", "identical to abhi-entropy crosswalk"),
    ("*/data/clean/climate.csv", "not merged", "contains only geo_id (no variables)"),
    ("*/data/clean/investment.csv", "not merged", "contains only geo_id (no variables)"),
    ("*/data/clean/dynamic_topsis_normalized_panel.csv", "verified duplicate", "min-max normalized TOPSIS inputs; raw_value matches master (checked); regenerated by run_entropy.py"),
    ("*/data/clean/school_place_crosswalk.csv", "not merged", "school-level (one row per school, several per GEO_ID); no documented city aggregation of these columns"),
    ("*/feature_plan.csv", "not merged", "planning list of candidate features and acquisition status (no city data)"),
    ("*/data/clean/*_dictionary.csv", "used", "definitions/units for the data dictionary"),
    ("*/outputs/historical_youth_sports_coverage.csv", "merged", "city-wave coverage of the youth sports measure"),
    ("*/outputs/historical_youth_sports_city_year.csv", "verified duplicate", "byte-identical to data/clean/historical_youth_sports_panel.csv"),
    ("*/outputs/*", "not merged", "entropy/weight/coverage outputs (feature- or category-level, not city variables)"),
]


def inventory() -> pd.DataFrame:
    rows, grouped = [], {}
    for base in (ABHI, URBAN):
        for p in sorted(base.rglob("*")):
            r = rel(p)
            if not p.is_file() or ".venv/" in r or not r.lower().endswith(STRUCT):
                continue
            decision, reason = next(((d, why) for g, d, why in DECISIONS if fnmatch.fnmatch(r, g)), ("UNREVIEWED", ""))
            if "/data/raw/" in r or "/_interim/" in r:          # summarize local caches by folder
                key = "/".join(r.split("/")[:4])
                grouped.setdefault(key, [0, decision, reason])[0] += 1
                continue
            rows.append(dict(path=r, files=1, decision=decision, reason=reason))
    rows += [dict(path=k + "/...", files=v[0], decision=v[1], reason=v[2]) for k, v in grouped.items()]
    inv = pd.DataFrame(rows)
    if (inv.decision == "UNREVIEWED").any():
        raise SystemExit(f"unreviewed source files: {inv.loc[inv.decision == 'UNREVIEWED', 'path'].tolist()}")
    return inv


if __name__ == "__main__":
    sys.exit(0 if build() else 1)

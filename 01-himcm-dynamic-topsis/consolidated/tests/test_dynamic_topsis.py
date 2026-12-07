"""Tests for the Dynamic TOPSIS model (run: python -m unittest discover -s consolidated/tests -t consolidated)."""
from __future__ import annotations

import re
import sys
import unittest
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import HERE, load_master  # noqa: E402
from dynamic_topsis import assemble, forecasts, imputation, inventory, reliability, weighting  # noqa: E402
from dynamic_topsis.run import RESULTS, run  # noqa: E402
from dynamic_topsis.topsis import topsis  # noqa: E402
from entropy import SUBCATEGORIES  # noqa: E402

YEARS = [2026, 2031, 2036, 2041]
PIPELINE = HERE / "dynamic_topsis"


class R:
    out = None
    master = None


def setUpModule():
    R.out = run(write=False, n_mc=50)
    R.master = load_master()


class TestCityUniverse(unittest.TestCase):
    def test_no_hardcoded_75_city_limit(self):                                                    # 1
        pat = re.compile(r"head\(\s*75\s*\)|\[\s*:\s*75\s*\]|nlargest\(\s*75|nsmallest\(\s*75|\.sample\(|iloc\[\s*:\s*75")
        for f in PIPELINE.glob("*.py"):
            with self.subTest(f.name):
                self.assertIsNone(pat.search(f.read_text()))
        self.assertGreater(len(R.out["universe"]), 75)

    def test_full_universe_processed(self):                                                       # 2, 15
        ids = set(R.master.GEO_ID)
        T, cls = R.out["values"], R.out["classes"]
        self.assertEqual(set(T.geo_id), ids)
        self.assertEqual(len(T), len(ids) * len(R.out["criteria"]) * len(YEARS))
        self.assertEqual(set(cls.geo_id), ids)                                   # every city classified, none dropped
        ranked = set(R.out["universe"])
        unranked = set(cls[~cls.reliability_class.isin(reliability.RANKED)].geo_id)
        self.assertEqual(ranked | unranked, ids)
        self.assertFalse(ranked & unranked)
        self.assertTrue((cls.set_index("geo_id").loc[sorted(unranked)].explanation.str.len() > 0).all())
        # a city is unranked only for an unresolved criterion or excess imputation
        bad = cls[(cls.reliability_class == "not_ranked_unresolved") & (cls.n_unresolved == 0)]
        self.assertTrue(bad.empty)

    def test_geo_ids_consistent(self):                                                            # 6
        U = R.out["universe"]
        self.assertTrue(all(isinstance(g, str) and len(g) == 7 and g.isdigit() for g in U))
        for y in YEARS:
            self.assertEqual(list(R.out["X"][y].index), sorted(U))               # same cities every year
            self.assertFalse(R.out["X"][y].index.duplicated().any())
        for f in (inventory.read_abhi_forecasts(), inventory.read_urban_forecasts()):
            self.assertTrue(set(f.geo_id) <= set(R.master.GEO_ID))


class TestForecastInventory(unittest.TestCase):
    def test_every_forecast_file_inventoried(self):                                               # 3
        found = {p.resolve() for p in HERE.parent.rglob("*.csv")
                 if ".venv" not in p.parts and "cache" not in p.parts and "results" not in p.parts
                 and "sensitivity-analysis" not in p.parts and "projected" not in p.parts
                 and re.search(r"(forecast|linear_models|projected)", p.name)}
        listed = {(HERE.parent / f).resolve() for f in R.out["files"].file}
        self.assertTrue(found <= listed, sorted(map(str, found - listed)))

    def test_every_eligible_metric_mapped(self):                                                  # 4, 5
        inv, crit = R.out["metrics"], R.out["criteria"]
        self.assertEqual(set(inv[inv.incorporated].feature), set(crit.feature))
        self.assertTrue(set(inv[~inv.incorporated].feature) <= set(inventory.NOT_INCORPORATED))
        self.assertTrue((inv[inv.incorporated].direction_in_file == inv[inv.incorporated].criterion_direction).all())
        self.assertFalse(crit.feature.duplicated().any())
        for y in YEARS:
            self.assertEqual(list(R.out["X"][y].columns), list(crit.feature))
        for name, mod in SUBCATEGORIES.items():
            self.assertEqual(crit[crit.module == name].set_index("feature").direction.to_dict(), mod.FEATURES)

    def test_port_reproduces_existing_forecast_file(self):
        master = R.master
        existing = pd.read_csv(forecasts.FORECAST_FILE, dtype={"geo_id": str})
        dd = pd.read_csv(HERE.parent / "abhi-entropy/outputs/data_dictionary.csv").set_index("feature")
        for name in ("economic", "healthcare", "education", "safety"):
            mod = SUBCATEGORIES[name]
            sel = mod.cohort(master)
            p = master[master.GEO_ID.isin(sel["cities"]) & master.year.between(sel["start"], sel["end"])]
            panel = p.rename(columns={"GEO_ID": "geo_id", "place_name": "city", "state_abbr": "state"})
            new = forecasts.linear_trend_forecasts(panel, mod.SUBCATEGORY, {f: mod.FEATURES[f] for f in sel["features"]},
                                                   dd.unit.to_dict())
            old = existing[existing.subcategory == mod.SUBCATEGORY]
            j = old.merge(new, on=["year", "geo_id", "feature"], suffixes=("_o", "_n"))
            with self.subTest(name):
                self.assertEqual(len(j), len(old))
                for c in ("linear_forecast_raw", "linear_forecast_domain_clipped", "annual_slope"):
                    np.testing.assert_allclose(j[c + "_n"], j[c + "_o"], rtol=1e-12, atol=1e-9)
        self.assertLess(R.out["info"]["file_vs_regenerated_max_abs_diff"], 1e-9)


class TestValuesByYear(unittest.TestCase):
    def test_evaluation_years(self):                                                              # 7
        self.assertEqual(assemble.EVAL_YEARS, YEARS)
        self.assertEqual(sorted(R.out["results"]), YEARS)
        self.assertEqual(sorted(R.out["values"].year.unique()), YEARS)

    def test_values_come_from_the_right_year(self):                                               # 8
        T = R.out["values"]
        self.assertTrue(set(T.provenance) <= {"existing_forecast", "model_generated", "imputed", "unresolved"})
        self.assertFalse(((T.year == 2026) & (T.provenance == "existing_forecast")).any())       # no file has 2026
        files = pd.concat([inventory.read_abhi_forecasts(), inventory.read_urban_forecasts()])
        ef = T[T.provenance == "existing_forecast"].merge(files, on=["year", "geo_id", "feature"], suffixes=("", "_f"))
        self.assertEqual(len(ef), int((T.provenance == "existing_forecast").sum()))
        np.testing.assert_array_equal(ef.value.to_numpy(), ef.linear_forecast_domain_clipped.to_numpy())
        # model-generated values are the trend at THAT year, not the last observation
        mg = T[(T.provenance == "model_generated") & (T.year > 2026)]
        self.assertGreater((mg.value != mg.last_value).mean(), 0.95)
        for y in YEARS:
            X = R.out["X"][y].stack().rename("x").reset_index()
            X.columns = ["geo_id", "feature", "x"]
            j = X.merge(T[T.year == y], on=["geo_id", "feature"])
            self.assertTrue((j.x == j.value).all())


class TestWeights(unittest.TestCase):
    def test_weights_recomputed_from_each_steps_matrix(self):                                     # 9
        # oracle: the entropy package's own implementation, applied to the projected matrix X(t) of every step
        from entropy import core
        crit = R.out["criteria"]
        for y, st in R.out["steps"].items():
            for sub, c in crit.groupby("subcategory", sort=False):
                conv = weighting.CONVENTIONS[weighting.module_method(sub)]
                ref = core.entropy_weights_one_year(st["X"][list(c.feature)], dict(zip(c.feature, c.direction)), **conv)
                got = st["weights"].set_index("feature").within_weight
                np.testing.assert_allclose(got.loc[ref.feature], ref.weight, atol=1e-12)
        for y in YEARS:
            self.assertIs(R.out["steps"][y]["X"], R.out["X"][y])
            np.testing.assert_allclose(R.out["results"][y]["V"], R.out["results"][y]["R"] * R.out["W"][y], atol=0)

    def test_every_step_ranked(self):
        self.assertEqual(sorted(R.out["steps"]), list(range(2026, 2042)))
        for y, st in R.out["steps"].items():
            w = st["weights"]
            self.assertTrue(np.isfinite(w[["within_weight", "effective_weight"]]).all().all())
            np.testing.assert_allclose(w.effective_weight.sum(), 1, atol=1e-12)
            s = st["result"]["scores"]
            self.assertEqual(sorted(s.index), sorted(R.out["universe"]))
            self.assertTrue(np.isfinite(s.closeness).all())

    def test_weights_not_static(self):                                                            # 10
        p = R.out["weights"].pivot(index="feature", columns="year", values="effective_weight")
        for a, b in zip(YEARS[:-1], YEARS[1:]):
            self.assertGreater((p[b] - p[a]).abs().max(), 1e-3)

    def test_weights_normalized(self):                                                            # 11
        W = R.out["weights"]
        for y in YEARS:
            wy = W[W.year == y]
            self.assertEqual(len(wy), len(R.out["criteria"]))
            self.assertTrue(np.isfinite(wy[["within_weight", "effective_weight"]]).all().all())
            self.assertTrue((wy.effective_weight >= 0).all())
            np.testing.assert_allclose(wy.groupby("subcategory").within_weight.sum(), 1, atol=1e-12)
            np.testing.assert_allclose(wy.effective_weight.sum(), 1, atol=1e-12)
            np.testing.assert_allclose(wy.effective_weight, wy.within_weight / 8, atol=1e-15)

    def test_extrapolation_guard_still_active(self):
        functions = pd.read_csv(HERE / "outputs" / "weight_functions.csv")
        for name, mod in SUBCATEGORIES.items():
            with self.subTest(name), self.assertRaises(ValueError):
                mod.weights_at(functions[functions.subcategory == mod.SUBCATEGORY], 2031)


class TestMissingData(unittest.TestCase):
    def test_imputed_values_traceable(self):                                                      # 13, 14
        T = R.out["values"]
        imp = T[T.provenance == "imputed"]
        self.assertGreater(len(imp), 0)
        self.assertTrue(imp.method.isin(["geo_donor", "state_median", "regression"]).all())
        self.assertTrue(np.isfinite(imp.uncertainty).all() and (imp.uncertainty > 0).all())
        self.assertTrue((imp.source_variables.str.len() > 0).all())
        self.assertTrue((imp.missing_reason.str.len() > 0).all())
        self.assertTrue((imp.value >= 0).all())
        # only methods accepted by cross-validation were used
        acc = R.out["imputation_audit"].drop_duplicates(["feature", "method"]).set_index(["feature", "method"]).accepted
        self.assertTrue(all(acc[(f, m)] for f, m in zip(imp.feature, imp.method)))
        self.assertTrue((R.out["imputation_audit"].query("accepted").mean_cv_r2 >= imputation.MIN_CV_R2).all())
        # the same city-criterion is treated identically in every year
        per = T[T.provenance.isin(["imputed", "unresolved"])].groupby(["geo_id", "feature"]).provenance.nunique()
        self.assertTrue((per == 1).all())

    def test_unresolved_values_are_not_filled(self):
        T = R.out["values"]
        un = T[T.provenance == "unresolved"]
        self.assertTrue(un.value.isna().all())
        self.assertTrue((un.missing_reason.str.len() > 0).all())
        self.assertFalse(un.geo_id.isin(R.out["universe"]).any())

    def test_model_generated_eligibility(self):
        T = R.out["values"]
        mg = T[T.provenance == "model_generated"]
        self.assertTrue((mg.n_obs >= assemble.MIN_OBS).all() and (mg.last_obs >= assemble.MIN_LAST_YEAR).all())

    def test_ranked_cities_respect_threshold(self):
        q = R.out["quality"]
        self.assertLessEqual(q[q.geo_id.isin(R.out["universe"])].imputed_weight_share.max(), R.out["threshold"] + 1e-12)
        self.assertIn(R.out["threshold"], reliability.THRESHOLD_CANDIDATES)


def reference_topsis(X: np.ndarray, w: np.ndarray, benefit: np.ndarray) -> np.ndarray:
    """Independent textbook TOPSIS (loops) for cross-checking."""
    m, n = X.shape
    C = np.zeros(m)
    norms = [np.sqrt(sum(X[i, j] ** 2 for i in range(m))) for j in range(n)]
    V = np.array([[w[j] * X[i, j] / norms[j] if norms[j] > 0 else 0.0 for j in range(n)] for i in range(m)])
    best = [V[:, j].max() if benefit[j] else V[:, j].min() for j in range(n)]
    worst = [V[:, j].min() if benefit[j] else V[:, j].max() for j in range(n)]
    for i in range(m):
        dp = np.sqrt(sum((V[i, j] - best[j]) ** 2 for j in range(n)))
        dn = np.sqrt(sum((V[i, j] - worst[j]) ** 2 for j in range(n)))
        C[i] = dn / (dp + dn) if dp + dn > 0 else 0.5
    return C


class TestTopsis(unittest.TestCase):
    def test_results_are_valid(self):                                                             # 12, 16
        crit = R.out["criteria"].set_index("feature")
        for y in YEARS:
            r = R.out["results"][y]
            X, w, s = R.out["X"][y], R.out["W"][y], r["scores"]
            with self.subTest(y):
                ben = crit.direction == "BENEFIT"
                np.testing.assert_allclose(r["ideals"].A_pos, r["V"].max().where(ben, r["V"].min()))
                np.testing.assert_allclose(r["ideals"].A_neg, r["V"].min().where(ben, r["V"].max()))
                self.assertTrue(np.isfinite(s.to_numpy(dtype=float)).all())
                self.assertTrue(s.closeness.between(0, 1).all())
                self.assertTrue(s.closeness.is_monotonic_decreasing)
                ref = reference_topsis(X.to_numpy(), w.to_numpy(), (crit.direction[X.columns] == "BENEFIT").to_numpy())
                np.testing.assert_allclose(s.closeness.reindex(X.index).to_numpy(), ref, atol=1e-12)

    def test_edge_cases(self):
        X = pd.DataFrame({"a": [1.0, 1.0], "b": [0.0, 0.0]}, index=["x", "y"])
        s = topsis(X, pd.Series({"a": 0.5, "b": 0.5}), pd.Series({"a": "BENEFIT", "b": "COST"}))["scores"]
        self.assertTrue((s.closeness == 0.5).all())
        with self.assertRaises(ValueError):
            topsis(X, pd.Series({"a": 0.7, "b": 0.7}), pd.Series({"a": "BENEFIT", "b": "COST"}))


class TestAnalysesAndOutputs(unittest.TestCase):
    def test_sensitivity_ran(self):                                                               # 18
        s = R.out["sensitivity"]
        self.assertEqual(s.scenario.nunique(), 6)
        self.assertEqual(len(s), 6 * len(YEARS))
        self.assertTrue(s.spearman_vs_primary.between(-1, 1).all())
        self.assertEqual(sorted(R.out["mc_summary"].year), YEARS)
        self.assertEqual(len(R.out["decomposition"]), 3 * (len(YEARS) - 1))

    def test_reproducible(self):                                                                  # 17
        again = run(write=False, n_mc=50)
        for y in YEARS:
            pd.testing.assert_frame_equal(again["results"][y]["scores"], R.out["results"][y]["scores"], check_exact=True)
        pd.testing.assert_frame_equal(again["mc_summary"], R.out["mc_summary"], check_exact=True)

    def test_written_outputs_match(self):                                                         # 19
        if not (RESULTS / "rankings_2041.csv").exists():
            self.skipTest("run consolidated/dynamic_topsis/run.py first")
        for y in YEARS:
            f = pd.read_csv(RESULTS / f"rankings_{y}.csv", dtype={"geo_id": str})
            self.assertEqual(sorted(f.geo_id), sorted(R.out["universe"]))
            np.testing.assert_allclose(f.set_index("geo_id").closeness.loc[R.out["results"][y]["scores"].index],
                                       R.out["results"][y]["scores"].closeness, atol=1e-12)
            self.assertTrue({"n_criteria", "n_imputed", "pct_imputed", "reliability_class"} <= set(f.columns))
        dm = pd.read_csv(RESULTS / "decision_matrices.csv", dtype={"geo_id": str}, usecols=["year", "geo_id", "feature"])
        self.assertEqual(set(dm.feature), set(R.out["criteria"].feature))
        self.assertEqual(set(dm.geo_id), set(R.master.GEO_ID))
        un = pd.read_csv(RESULTS / "unranked_cities.csv", dtype={"geo_id": str})
        self.assertEqual(len(un) + len(R.out["universe"]), R.master.GEO_ID.nunique())


if __name__ == "__main__":
    unittest.main()

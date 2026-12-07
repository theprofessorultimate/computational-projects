"""Tests for the consolidated entropy functions.

Run from the repository root:  python -m unittest discover -s consolidated/tests -t consolidated
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import ABHI, URBAN, load_master  # noqa: E402
from entropy import SUBCATEGORIES, core, methods, time_functions  # noqa: E402
from entropy.methods import STANDARD_COLUMNS  # noqa: E402
from tests import _originals  # noqa: E402

ABHI_OUT = ABHI / "outputs"
URB_OUT = URBAN / "outputs"
ABHI_MODULES = ["economic", "healthcare", "education", "safety"]
URBAN_MODULES = ["environmental", "youth_community", "transportation", "city_investment"]


class Results:
    """Compute everything once for all tests."""
    master = None
    weights, functions, fitted, curves = {}, {}, {}, {}

    @classmethod
    def load(cls):
        if cls.master is not None:
            return
        cls.master = load_master()
        for name, mod in SUBCATEGORIES.items():
            if name in URBAN_MODULES:
                w = pd.concat([mod.entropy_weights(cls.master), mod.entropy_weights(cls.master, "annual_complete_case")])
                cls.curves[name] = mod.entropy_curves(cls.master)
            else:
                w = mod.entropy_weights(cls.master)
            cls.weights[name] = w
            cls.functions[name], _, cls.fitted[name] = mod.weight_functions(w)


def setUpModule():
    Results.load()


class TestStructureAndValidity(unittest.TestCase):
    def test_every_subcategory_runs_with_standard_structure(self):
        self.assertEqual(len(SUBCATEGORIES), 8)
        for name, w in Results.weights.items():
            with self.subTest(name):
                self.assertEqual(list(w.columns), STANDARD_COLUMNS)
                self.assertEqual(w.subcategory.nunique(), 1)
                self.assertFalse(w.duplicated(["sample_mode", "year", "feature"]).any())
                self.assertEqual(list(Results.functions[name].columns), time_functions.FUNCTION_COLUMNS)

    def test_weights_are_valid(self):
        for name, w in Results.weights.items():
            with self.subTest(name):
                self.assertTrue((w.weight >= 0).all())
                s = w.groupby(["sample_mode", "year"]).weight.sum()
                np.testing.assert_allclose(s, 1, atol=1e-12)
                self.assertTrue(w.entropy.between(0 - 1e-12, 1 + 1e-12).all())
                np.testing.assert_allclose(w.divergence, 1 - w.entropy)

    def test_time_periods_preserved(self):
        expected = {"economic": (2010, 2024), "healthcare": (2015, 2024), "education": (2010, 2024),
                    "safety": (2010, 2024)}
        for name, w in Results.weights.items():
            with self.subTest(name):
                lo, hi = expected.get(name, (2010, 2024))
                for _, g in w.groupby("sample_mode"):
                    self.assertEqual(sorted(g.year.unique()), list(range(lo, hi + 1)))
                f = Results.fitted[name]
                self.assertEqual(sorted(f.year.unique()), list(range(lo, hi + 1)))

    def test_weights_at_years_and_extrapolation_guard(self):
        for name, fn in Results.functions.items():
            mod = SUBCATEGORIES[name]
            with self.subTest(name):
                lo, hi = int(fn.fit_start.iloc[0]), int(fn.fit_end.iloc[0])
                for y in (lo, (lo + hi) // 2, hi):
                    v = mod.weights_at(fn, y)
                    self.assertAlmostEqual(v.sum(), 1, places=12)
                    self.assertTrue((v >= 0).all())
                with self.assertRaises(ValueError):
                    mod.weights_at(fn, hi + 1)
                with self.assertWarns(UserWarning):
                    v = mod.weights_at(fn, hi + 1, allow_extrapolation=True)
                self.assertAlmostEqual(v.sum(), 1, places=12)

    def test_subcategories_are_separate(self):
        feats = {n: set(w.feature) for n, w in Results.weights.items()}
        names = list(feats)
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                self.assertFalse(feats[a] & feats[b], f"{a} and {b} share features")

    def test_core_edge_cases(self):
        X = pd.DataFrame({"a": [1.0, 2, 3, 4], "b": [5.0, 5, 5, 5], "c": [0.0, 0, 0, 9]})
        w = core.entropy_weights_one_year(X, {"a": "BENEFIT", "b": "COST", "c": "COST"})
        self.assertEqual(w.set_index("feature").loc["b", "weight"], 0)       # constant -> weight 0
        self.assertAlmostEqual(w.weight.sum(), 1)
        const = pd.DataFrame({"a": [2.0, 2, 2], "b": [1.0, 1, 1]})
        with self.assertRaises(ValueError):
            core.entropy_weights_one_year(const, {"a": "BENEFIT", "b": "BENEFIT"})
        eq = core.entropy_weights_one_year(const, {"a": "BENEFIT", "b": "BENEFIT"}, all_zero_divergence="equal")
        np.testing.assert_allclose(eq.weight, 0.5)
        with self.assertRaises(ValueError):
            core.entropy_weights_one_year(pd.DataFrame({"a": [1.0, np.nan]}), {"a": "BENEFIT"})


class TestAgreesWithOriginalOutputs(unittest.TestCase):
    """The consolidated code reproduces the files the original implementations wrote."""

    def test_abhi_yearly_weights(self):
        orig = pd.read_csv(ABHI_OUT / "weights_by_year_long.csv")
        for name in ABHI_MODULES:
            w = Results.weights[name]
            o = orig[orig.subcategory == w.subcategory.iloc[0]]
            j = o.merge(w, on=["feature", "year"], suffixes=("_o", "_n"))
            with self.subTest(name):
                self.assertEqual(len(j), len(o))
                self.assertEqual(len(j), len(w))
                np.testing.assert_allclose(j.weight_n, j.weight_o, rtol=0, atol=1e-12)

    def test_abhi_cohorts(self):
        short = {"economic": "economic", "healthcare": "healthcare", "education": "education", "safety": "safety"}
        for name in ABHI_MODULES:
            cp = pd.read_csv(ABHI / f"data/clean/city_panel_{short[name]}.csv", dtype={"geo_id": str})
            sel = SUBCATEGORIES[name].cohort(Results.master)
            with self.subTest(name):
                self.assertEqual(set(sel["cities"]), set(cp.geo_id))
                self.assertEqual((sel["start"], sel["end"]), (cp.year.min(), cp.year.max()))
                self.assertEqual(sel["features"], [c for c in cp.columns if c not in ("geo_id", "city", "state", "year")])

    def test_abhi_time_functions(self):
        wf = pd.read_csv(ABHI_OUT / "weight_functions.csv")
        fw = pd.read_csv(ABHI_OUT / "fitted_weights_by_year.csv")
        for name in ABHI_MODULES:
            fn, fit = Results.functions[name], Results.fitted[name]
            sub = fn.subcategory.iloc[0]
            with self.subTest(name):
                o = wf[wf.subcategory == sub].set_index("feature").chosen_family
                self.assertEqual(fn.set_index("feature").model.to_dict(), o.to_dict())
                j = fw[fw.subcategory == sub].merge(fit, on=["feature", "year"], suffixes=("_o", "_n"))
                self.assertEqual(len(j), len(fit))
                # scipy curve_fit convergence tolerance: power-law fits agree to ~1e-9.
                np.testing.assert_allclose(j.fitted_weight_n, j.fitted_weight_o, rtol=0, atol=1e-8)

    def test_urban_yearly_weights_both_modes(self):
        orig = pd.read_csv(URB_OUT / "dynamic_topsis_entropy_weights.csv")
        for name in URBAN_MODULES:
            w = Results.weights[name]
            o = orig[orig.category == w.subcategory.iloc[0]]
            j = o.merge(w, on=["sample_mode", "year", "feature"])
            with self.subTest(name):
                self.assertEqual(len(j), len(o))
                self.assertEqual(len(j), len(w))
                self.assertTrue((j.cities == j.n_cities).all())
                np.testing.assert_allclose(j.weight, j.category_specific_weight, rtol=0, atol=1e-12)
                np.testing.assert_allclose(j.entropy, j.normalized_entropy, rtol=0, atol=1e-12)
                # The original read historical_panel.csv, whose values differ from the component panels
                # by <= 4e-12 (floating-point noise in the source files), hence the small tolerance.
                np.testing.assert_allclose(j.min_value_x, j.min_value_y, rtol=1e-12, atol=1e-9)

    def test_urban_time_functions(self):
        summ = pd.read_csv(URB_OUT / "dynamic_topsis_weight_fit_summary.csv")
        curves = pd.read_csv(URB_OUT / "dynamic_topsis_weight_fit_curves.csv")
        for name in URBAN_MODULES:
            fn, fit = Results.functions[name], Results.fitted[name]
            sub = fn.subcategory.iloc[0]
            with self.subTest(name):
                o = summ[summ.category == sub].set_index("feature").selected_model
                self.assertEqual(fn.set_index("feature").model.to_dict(), o.to_dict())
                j = curves[curves.category == sub].merge(fit, on=["feature", "year"])
                self.assertEqual(len(j), len(fit))
                np.testing.assert_allclose(j.fitted_weight, j.fitted_category_weight, rtol=0, atol=1e-9)

    def test_urban_binned_curves(self):
        allc = pd.concat(Results.curves.values())
        o = pd.read_csv(URB_OUT / "entropy_by_feature_year.csv")
        n = allc[allc.curve == "binned_balanced_2010_2024"]
        j = o.merge(n, on=["feature", "year"], suffixes=("_o", "_n"))
        self.assertEqual(len(j), len(o))
        np.testing.assert_allclose(j.entropy_normalized_n, j.entropy_normalized_o, rtol=0, atol=1e-12)
        o = pd.read_csv(URB_OUT / "investment_entropy_by_feature_year.csv")
        n = allc[(allc.curve == "investment_zero_bin") & (allc["mode"] == "zeros_as_reported")]
        j = o.merge(n, on=["feature", "year"], suffixes=("_o", "_n"))
        self.assertEqual(len(j), len(o))
        np.testing.assert_allclose(j.entropy_normalized_n, j.entropy_normalized_o, rtol=0, atol=1e-12)
        o = pd.read_csv(URB_OUT / "investment_entropy_zero_sensitivity.csv").dropna(subset=["entropy_normalized_zeros_missing"])
        n = allc[(allc.curve == "investment_zero_bin") & (allc["mode"] == "zeros_missing")]
        j = o.merge(n, on=["feature", "year"])
        self.assertEqual(len(j), len(o))
        np.testing.assert_allclose(j.entropy_normalized, j.entropy_normalized_zeros_missing, rtol=0, atol=1e-12)
        o = pd.read_csv(URB_OUT / "youth_sports_entropy_by_wave.csv")
        n = allc[allc.curve == "youth_sports_by_wave"]
        j = o.merge(n, on="year", suffixes=("_o", "_n"))
        self.assertEqual(len(j), 4)
        np.testing.assert_allclose(j.entropy_normalized_n, j.entropy_normalized_o, rtol=0, atol=1e-12)

    def test_urban_category_mean_entropy(self):
        o = pd.read_csv(URB_OUT / "historical_shannon_entropy_by_category_year.csv")
        n = methods.category_entropy(pd.concat([Results.weights[m] for m in URBAN_MODULES]))
        n = n[n.sample_mode == "balanced_2010_2024"].rename(columns={"subcategory": "category"})
        j = o.merge(n, on=["category", "year"], suffixes=("_o", "_n"))
        self.assertEqual(len(j), len(o))
        np.testing.assert_allclose(j.shannon_entropy_normalized_n, j.shannon_entropy_normalized_o, rtol=0, atol=1e-12)


class TestAgreesWithOriginalFunctions(unittest.TestCase):
    """Representative synthetic inputs through the original function code and the consolidated code."""

    def setUp(self):
        rng = np.random.default_rng(2026)
        X = pd.DataFrame(rng.gamma(2.0, 3.0, size=(60, 5)), columns=list("abcde"))
        X["c"] = 7.0                         # constant feature
        X.loc[:9, "d"] = 0.0                 # zeros
        self.X = X
        self.dirs = {"a": "BENEFIT", "b": "COST", "c": "COST", "d": "BENEFIT", "e": "COST"}

    def test_abhi_normalize_and_entropy_weights(self):
        f = _originals.notebook_functions({"minmax_normalize", "entropy_weights"})
        Z, _ = f["minmax_normalize"](self.X, self.dirs)
        w_orig, e_orig, _ = f["entropy_weights"](Z)
        new = core.entropy_weights_one_year(self.X, self.dirs, cost_form="one_minus").set_index("feature")
        np.testing.assert_allclose(new.weight, w_orig[new.index], rtol=0, atol=1e-14)
        np.testing.assert_allclose(new.entropy, e_orig[new.index], rtol=0, atol=1e-14)

    def test_urban_binned_entropy_functions(self):
        shannon = _originals.urban_function("12_entropy.py", "shannon")
        zero_bin = _originals.urban_function("14_investment_entropy.py", "entropy")
        v = self.X.d.to_numpy()
        edges = core.quantile_edges(v[v > 0], 5)
        self.assertEqual(core.binned_entropy(v, edges), shannon(v, edges))
        for has_zero in (True, False):
            self.assertEqual(core.binned_entropy_zero_bin(v, edges, has_zero), zero_bin(v, edges, has_zero))

    def test_urban_curve_fit_functions(self):
        cfu = _originals.urban_curve_fit_utils()
        x = np.arange(15, dtype=float)
        y = 0.2 + 0.01 * x - 0.0006 * x ** 2 + np.random.default_rng(1).normal(0, 0.004, 15)
        for name in cfu.MODELS:
            c_o, hat_o, m_o = cfu.evaluate(name, x, y)
            c_n, m_n = time_functions.model_evaluate(name, x, y)
            np.testing.assert_allclose(c_n, c_o, rtol=0, atol=1e-12)
            self.assertAlmostEqual(m_n["loocv_r2"], m_o["loocv_r_squared"], places=12)

    def test_abhi_fit_family(self):
        f = _originals.notebook_functions({"fit_family", "f_const", "f_lin", "f_quad", "f_exp", "f_sat", "f_logis", "f_pow"})
        ns = f["fit_family"].__globals__
        ns["FAMILIES"] = {k: (v[0], v[1], "") for k, v in time_functions.FAMILIES.items()}
        t = np.arange(12, dtype=float)
        w = 0.15 * np.exp(0.03 * t) + np.random.default_rng(3).normal(0, 0.003, 12)
        for name in time_functions.FAMILIES:
            a, b = f["fit_family"](name, t, w), time_functions.fit_family(name, t, w)
            if a is None:
                self.assertIsNone(b)
            else:
                np.testing.assert_allclose(b, a, rtol=0, atol=1e-12)


if __name__ == "__main__":
    unittest.main()

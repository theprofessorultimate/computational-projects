"""Load the ORIGINAL entropy functions straight from the source folders, without running the
scripts (which download data or need config): function definitions are extracted with `ast` from
the urban scripts and from the abhi-entropy notebook cells."""
from __future__ import annotations

import ast
import importlib.util
import json
import math

import numpy as np
import pandas as pd
from scipy import optimize, stats

from common import ABHI, URBAN


def _defs_from_source(source: str, names: set[str], namespace: dict) -> dict:
    tree = ast.parse(source)
    body = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    exec(compile(ast.Module(body=body, type_ignores=[]), "<original>", "exec"), namespace)
    return {n: namespace[n] for n in names}


def urban_function(script: str, name: str):
    src = (URBAN / script).read_text()
    return _defs_from_source(src, {name}, {"np": np, "pd": pd})[name]


def urban_curve_fit_utils():
    spec = importlib.util.spec_from_file_location("orig_curve_fit_utils", URBAN / "curve_fit_utils.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def notebook_functions(names: set[str]) -> dict:
    nb = json.loads((ABHI / "abhi_entropy_weights.ipynb").read_text())
    src = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
    # Keep only top-level function definitions; ignore everything that executes.
    tree = ast.parse(src)
    keep = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    ns = {"np": np, "pd": pd, "optimize": optimize, "stats": stats, "math": math}
    exec(compile(ast.Module(body=keep, type_ignores=[]), "<notebook>", "exec"), ns)
    return {n: ns[n] for n in names}

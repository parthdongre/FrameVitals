"""Alternate warm drift calls against a trusted checkout with the same scientific helpers."""

import argparse
import importlib.util
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from framevitals import drift_analysis


def compare(original, n, m, seed):
    rng = np.random.default_rng(seed)
    a = pd.DataFrame(rng.normal(size=(n, m)), columns=[f"x{i}" for i in range(m)])
    b = pd.DataFrame(rng.normal(size=(n, m)), columns=a.columns)
    b["x0"] += 1
    methods = [("before", original), ("after", drift_analysis)]
    for rep in range(7):
        row = {"n": n, "m": m, "seed": seed, "rep": rep}
        results = {}
        for label, module in methods if rep % 2 else reversed(methods):
            start = time.perf_counter()
            results[label] = module.compare_datasets(a, b)
            row[label] = time.perf_counter() - start
        for x, y in zip(results["before"]["columns"], results["after"]["columns"], strict=True):
            np.testing.assert_allclose(
                x.pop("energy_distance"), y.pop("energy_distance"), rtol=1e-13
            )
        if results["before"] != results["after"]:
            raise AssertionError("Drift results changed")
        if rep:
            yield row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    spec = importlib.util.spec_from_file_location(
        "original", args.before / "src/framevitals/drift_analysis.py"
    )
    original = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(original)
    rows = [
        row
        for n, m in [(2000, 24), (100000, 2)]
        for seed in (11, 29, 47)
        for row in compare(original, n, m, seed)
    ]
    args.output.write_text(json.dumps(rows, indent=2) + "\n")
    print(pd.DataFrame(rows).groupby(["n", "m"])[["before", "after"]].median())

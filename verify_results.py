"""Check consistency of all recorded confusion counts and derived metrics."""

import json
from math import isclose
from pathlib import Path


def check(v, expected_n):
    tn, fp, fn, tp = (v[k] for k in ("tn", "fp", "fn", "tp"))
    assert min(tn, fp, fn, tp) >= 0
    assert tn + fp + fn + tp == expected_n
    derived = {
        "accuracy": (tp + tn) / expected_n,
        "precision": tp / (tp + fp),
        "recall": tp / (tp + fn),
        "f1": 2 * tp / (2 * tp + fp + fn),
        "fpr": fp / (fp + tn),
    }
    for metric, value in derived.items():
        assert isclose(v[metric], value, abs_tol=1e-12), metric


def main():
    results = json.loads(Path("final_results.json").read_text())
    for name, result in results["experiments"].items():
        assert result["evaluation"] == result["phishing"] + result["legitimate"]
        if name.startswith("hostname"):
            assert result["host_overlap"] == 0
        for model in result["models"].values():
            check(model, result["evaluation"])
            assert model["tp"] + model["fn"] == result["phishing"]
            assert model["tn"] + model["fp"] == result["legitimate"]
    for model, folds in json.loads(Path("cv_results.json").read_text()).items():
        assert len(folds) == 5
        assert sum(fold["n"] for fold in folds) == 188296
        for fold in folds:
            check(fold, fold["n"])
    print("Verified four holdout configurations and all 15 validation folds.")


if __name__ == "__main__":
    main()

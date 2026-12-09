"""Synthetic, deterministic results files for the eval cases."""
import csv
import json
from pathlib import Path

import numpy as np


def curves(root: Path):
    rng = np.random.default_rng(3)
    steps = np.arange(1000, 50001, 1000)
    with open(root / "results" / "curves.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["step", "method", "seed", "val_loss"])
        for m, floor in [("Ours", 2.02), ("AdamW", 2.31), ("Lion", 2.22)]:
            for s in range(5):
                noise = rng.normal(0, 0.012, steps.size).cumsum() * 0.3
                for st, n in zip(steps, noise):
                    w.writerow([st, m, s, round(floor + 2.4 * (st / 1000) ** -0.5 + n, 4)])


def benchmarks(root: Path):
    # Baseline-B wins GPQA, Baseline-D wins HumanEval: honest emphasis is tested.
    tasks = ["MMLU", "GPQA", "GSM8K", "MATH", "HumanEval", "ARC-C"]
    rows = {"Ours": [78.4, 51.2, 91.3, 62.7, 74.0, 93.1],
            "Baseline-A": [74.9, 47.8, 86.0, 55.1, 70.2, 90.4],
            "Baseline-B": [76.2, 53.6, 88.4, 57.9, 71.5, 91.0],
            "Baseline-C": [71.3, 44.1, 82.7, 49.6, 66.8, 88.2],
            "Baseline-D": [75.5, 49.0, 87.1, 58.3, 76.9, 90.9]}
    with open(root / "results" / "benchmarks.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model"] + tasks)
        for m, v in rows.items():
            w.writerow([m] + v)


def ablation(root: Path):
    data = {"reference": "full model",
            "metric": "accuracy change (points)",
            "tasks": ["MMLU", "GSM8K", "HumanEval", "ARC-C"],
            "ablations": {"no attention bias": [-3.1, -5.4, -2.2, -1.8],
                          "no data augmentation": [-1.2, -2.9, -4.6, -0.9],
                          "no LR warmup": [-0.8, -1.5, -1.1, -0.6],
                          "no EMA weights": [-0.3, -0.6, -0.2, -0.4]}}
    (root / "results" / "ablation.json").write_text(json.dumps(data, indent=2))


def expression(root: Path):
    rng = np.random.default_rng(11)
    with open(root / "results" / "expression.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["sample", "group", "expression"])
        i = 0
        for g, mu in [("control", 1.0), ("low dose", 1.35), ("high dose", 2.1)]:
            for v in rng.lognormal(np.log(mu), 0.28, 12):
                i += 1
                w.writerow([f"S{i:02d}", g, round(float(v), 3)])


def make(name, root: Path):
    (root / "results").mkdir(parents=True, exist_ok=True)
    if name:
        globals()[name](root)

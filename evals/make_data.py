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


def latency(root: Path):
    # Ours is bimodal (cache hit / miss): a plot that hides that shape fails.
    rng = np.random.default_rng(5)
    hit = rng.random(200) < 0.6
    ours = np.where(hit, rng.lognormal(np.log(45), 0.18, 200), rng.lognormal(np.log(140), 0.22, 200))
    rows = {"Ours": ours,
            "Baseline-A": rng.lognormal(np.log(120), 0.30, 200),
            "Baseline-B": rng.lognormal(np.log(95), 0.45, 200)}
    with open(root / "results" / "latency.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["system", "request", "latency_ms"])
        for s, v in rows.items():
            for i, x in enumerate(v):
                w.writerow([s, i, round(float(x), 2)])


def survival(root: Path):
    rng = np.random.default_rng(8)
    with open(root / "results" / "episodes.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["agent", "steps", "failed"])
        for a, scale in [("Ours", 420.0), ("Baseline", 210.0)]:
            for x in rng.weibull(1.4, 60) * scale:
                w.writerow([a, max(1, int(min(x, 500))), int(x < 500)])


def ablation_runs(root: Path):
    rng = np.random.default_rng(13)
    configs = [(1, 1, 1), (0, 1, 1), (1, 0, 1), (1, 1, 0), (0, 0, 0)]
    base = np.array([41.0, 33.0, 62.0])
    gain = {"retrieval": np.array([6.1, 5.2, 4.0]), "reranker": np.array([1.8, 2.6, 0.9]),
            "cot": np.array([0.7, 3.4, -0.4])}
    with open(root / "results" / "ablation_runs.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["retrieval", "reranker", "cot", "seed", "NQ", "HotpotQA", "TriviaQA"])
        for r, k, c in configs:
            mu = base + r * gain["retrieval"] + k * gain["reranker"] + c * gain["cot"]
            for s in range(3):
                w.writerow([r, k, c, s] + [round(float(x), 2) for x in mu + rng.normal(0, 0.4, 3)])


def scaling(root: Path):
    rng = np.random.default_rng(21)
    params = np.array([70e6, 160e6, 410e6, 1.0e9, 2.8e9, 6.9e9])
    tokens = 20 * params
    compute = 6 * params * tokens
    loss = 12.0 * compute ** -0.048 * np.exp(rng.normal(0, 0.006, params.size))
    with open(root / "results" / "scaling.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["params", "tokens", "compute_flops", "val_loss"])
        for n, d, c, l in zip(params, tokens, compute, loss):
            w.writerow([f"{n:.3g}", f"{d:.3g}", f"{c:.3g}", round(float(l), 4)])


def make(name, root: Path):
    (root / "results").mkdir(parents=True, exist_ok=True)
    if name:
        globals()[name](root)

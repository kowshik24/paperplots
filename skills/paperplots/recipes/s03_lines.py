"""3. Change over time or steps: lines."""
import matplotlib.pyplot as plt
import numpy as np

import paperplots as pp
from _registry import recipe

STEPS = np.linspace(0, 50_000, 101)


def _curve(final, speed, seed, n=1):
    rng = np.random.default_rng(seed)
    # seeds differ in where they settle and how fast, not only in step noise
    off = rng.normal(0, 0.035, (n, 1))
    sp = speed * (1 + rng.normal(0, 0.08, (n, 1)))
    return final + off + 2.2 * np.exp(-STEPS / sp) + rng.normal(0, 0.012, (n, len(STEPS)))


@recipe("Line plot")
def line_plot(fig):
    ax = fig.subplots()
    x = np.arange(1, 9)
    for n, y, c in [("Base-A", 40 + 3.1 * x, pp.NEUTRAL), ("Ours", 42 + 4.4 * x, pp.FOCAL)]:
        ax.plot(x, y, marker="o", color=c, label=n)
    ax.set_xlabel("Number of demonstrations")
    ax.set_ylabel("Accuracy (%)")
    pp.label_line_ends(ax, ax.lines)


@recipe("Training curve (loss vs steps)")
def training_curve(fig):
    ax = fig.subplots()
    for n, (f, sp), c in [("AdamW", (2.65, 9000), pp.NEUTRAL), ("Ours", (2.35, 6000), pp.FOCAL)]:
        ax.plot(STEPS, _curve(f, sp, 0)[0], color=c, label=n)
    pp.k_axis(ax, "x")
    ax.set_ylim(2.2, 4.2)
    ax.set_xlabel("Training steps")
    ax.set_ylabel("Validation loss")
    pp.goodness_cue(ax, "lower is better", loc="upper right")
    pp.label_line_ends(ax, ax.lines)


@recipe("Line + shaded band (mean ± std over seeds)")
def line_band(fig):
    ax = fig.subplots()
    for seed, (n, (f, sp), c) in enumerate([("AdamW", (2.65, 9000), pp.NEUTRAL),
                                            ("Lion", (2.55, 8000), "#E69F00"),
                                            ("Ours", (2.35, 6000), pp.FOCAL)]):
        runs = _curve(f, sp, seed, n=5)
        pp.line_with_band(ax, STEPS, runs, n, c, band="std", focal=n == "Ours")
    pp.k_axis(ax, "x")
    ax.set_ylim(2.2, 4.2)
    ax.set_xlabel("Training steps")
    ax.set_ylabel("Validation loss")
    pp.label_line_ends(ax, [l for l in ax.lines if l.get_label()[0] != "_"])
    ax.set_title("band = ±1 std, 5 seeds", fontsize=plt.rcParams["legend.fontsize"])


@recipe("Step plot (LR schedule)")
def step_plot(fig):
    ax = fig.subplots()
    epochs = np.arange(0, 91)
    lr = 0.1 * 0.1 ** np.searchsorted([30, 60, 80], epochs, side="right")
    ax.step(epochs, lr, where="post", color=pp.FOCAL)
    ax.set_yscale("log")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Learning rate (log)")
    for e in (30, 60, 80):
        ax.axvline(e, color=pp.GRID, lw=0.6, zorder=0)


@recipe("Area chart")
def area_chart(fig):
    ax = fig.subplots()
    t = np.arange(0, 48)
    gpu = 60 + 25 * np.sin(t / 5) + np.random.default_rng(0).normal(0, 3, len(t))
    ax.fill_between(t, gpu, color=pp.lighten(pp.FOCAL, 0.6), lw=0)
    ax.plot(t, gpu, color=pp.FOCAL, lw=1)
    ax.set_ylim(0, 100)
    ax.set_xlim(0, 47)
    ax.set_xlabel("Hour")
    ax.set_ylabel("GPU utilization (%)")


@recipe("Stacked area (mix over time)", aspect=0.8)
def stacked_area(fig):
    ax = fig.subplots()
    t = np.linspace(0, 1, 50)
    web = 0.6 - 0.25 * t
    code = 0.15 + 0.15 * t
    math = 0.1 + 0.1 * t
    books = 1 - web - code - math
    parts = [web, code, math, books]
    names = ["Web", "Code", "Math", "Books"]
    colors = ["#C9CFF3", "#8794E0", "#4E62D9", "#2A3580"]
    ax.stackplot(t * 100, parts, colors=colors, lw=0)
    cum = np.cumsum(parts, axis=0)
    for k, (n, c) in enumerate(zip(names, colors)):
        mid = (cum[k] - parts[k] / 2)[-1]
        ax.text(101.5, mid, n, va="center", fontsize=plt.rcParams["legend.fontsize"])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Training progress (%)")
    ax.set_ylabel("Share of tokens")


@recipe("Sparkline (tiny trend)", aspect=0.45)
def sparkline_row(fig):
    axes = fig.subplots(3, 1)
    rng = np.random.default_rng(1)
    for ax, n in zip(axes, ["MMLU", "GSM8K", "HumanEval"]):
        y = np.cumsum(rng.normal(0.3, 1, 30)) + 50
        ax.plot(y, color=pp.TEXT, lw=0.7)
        ax.plot(len(y) - 1, y[-1], "o", color=pp.FOCAL, ms=2.5)
        ax.annotate(f"{y[-1]:.1f}", (len(y) - 1, y[-1]), xytext=(4, 0),
                    textcoords="offset points", va="center", color=pp.FOCAL,
                    fontsize=plt.rcParams["legend.fontsize"])
        ax.set_xlim(0, len(y) + 5)                 # room for the end value
        ax.set_xticks([]); ax.set_yticks([])
        ax.spines[["left", "bottom"]].set_visible(False)
        ax.set_ylabel(n, rotation=0, ha="right", va="center",
                      fontsize=plt.rcParams["legend.fontsize"])


@recipe("Two y-axes (use rarely)")
def twin_axis(fig):
    ax = fig.subplots()
    x = np.arange(1, 13)
    acc = 50 + 20 * (1 - np.exp(-x / 4))
    cost = 2 ** (x / 2)
    ax.plot(x, acc, color=pp.FOCAL, marker="o", ms=3)
    ax.set_ylabel("Accuracy (%)", color=pp.FOCAL)
    ax.tick_params(axis="y", labelcolor=pp.FOCAL)
    ax2 = ax.twinx()
    ax2.spines["right"].set_visible(True)
    ax2.plot(x, cost, color=pp.TEXT, ls="--", marker="s", ms=2.5)
    ax2.set_ylabel("Cost ($, dashed)")
    ax2.set_yscale("log")
    ax2.set_yticks([2, 8, 32], ["2", "8", "32"])
    ax2.yaxis.set_minor_formatter(plt.NullFormatter())
    ax.set_xlabel("Search depth")

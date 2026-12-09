"""15. Layouts: how to arrange panels."""
import matplotlib.pyplot as plt
import numpy as np

import paperplots as pp
from _registry import recipe

STEPS = np.linspace(0, 10, 60)


def _curve(rate, seed):
    rng = np.random.default_rng(seed)
    return 90 - 60 * np.exp(-rate * STEPS) + rng.normal(0, 0.8, len(STEPS))


@recipe("Small multiples (shared axes)", width="full", aspect=0.3)
def small_multiples(fig):
    axes = fig.subplots(1, 4, sharex=True, sharey=True)
    for k, (ax, task) in enumerate(zip(axes, ["MMLU", "GSM8K", "HumanEval", "ARC"])):
        ax.plot(STEPS, _curve(0.3 + 0.05 * k, k), color=pp.NEUTRAL, lw=1)
        ax.plot(STEPS, _curve(0.45 + 0.05 * k, k + 9), color=pp.FOCAL, lw=1.3)
        ax.set_title(task, loc="center")
        ax.set_xlabel("Tokens (B)")
        ax.set_xticks([0, 5, 10])               # round ticks, not 2.5 / 7.5
    axes[0].set_ylabel("Accuracy (%)")
    axes[-1].text(10, 33, "Base", ha="right", color=pp.NEUTRAL,
                  fontsize=plt.rcParams["legend.fontsize"])
    axes[-1].text(10, 42, "Ours", ha="right", color=pp.FOCAL,
                  fontsize=plt.rcParams["legend.fontsize"])


@recipe("Multi-panel (a, b, c): one claim, several views", width="full", aspect=0.32)
def multi_panel(fig):
    a, b, c = fig.subplots(1, 3, gridspec_kw=dict(width_ratios=[1.2, 1, 1]))
    a.plot(STEPS, _curve(0.3, 0), color=pp.NEUTRAL, label="Base")
    a.plot(STEPS, _curve(0.5, 1), color=pp.FOCAL, label="Ours")
    a.set_xlabel("Tokens (B)"); a.set_ylabel("Accuracy (%)")
    a.legend(loc="lower right")
    b.bar(["Base", "Ours"], [71, 79], color=[pp.NEUTRAL, pp.FOCAL], width=0.55)
    b.set_ylim(0, 90); b.set_ylabel("Final acc. (%)")
    b.tick_params(axis="x", length=0)
    x = np.array([1, 3, 7, 13])
    c.plot(x, [60, 66, 71, 75], "o-", color=pp.NEUTRAL, ms=3)
    c.plot(x, [67, 73, 77, 80], "o-", color=pp.FOCAL, ms=3)
    c.set_xscale("log"); c.set_xticks(x, [f"{v}B" for v in x])
    c.xaxis.set_minor_formatter(plt.NullFormatter())
    c.set_xlabel("Params"); c.set_ylabel("Accuracy (%)")
    for ax, letter in zip((a, b, c), "abc"):
        pp.panel_letter(ax, letter)


@recipe("Inset plot (zoom on a detail)")
def inset_plot(fig):
    ax = fig.subplots()
    y0, y1 = _curve(0.3, 0), _curve(0.33, 1)
    ax.plot(STEPS, y0, color=pp.NEUTRAL)
    ax.plot(STEPS, y1, color=pp.FOCAL)
    ax.set_xlabel("Tokens (B)"); ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(25, 100)
    ins = pp.zoom_inset(ax, [0.5, 0.1, 0.45, 0.38], (7.5, 10), (84, 91))
    ins.tick_params(labelbottom=False)
    ins.set_yticks([85, 88, 91])
    ins.plot(STEPS, y0, color=pp.NEUTRAL)
    ins.plot(STEPS, y1, color=pp.FOCAL)


@recipe("Broken axis (lines only, never bars)")
def broken_axis(fig):
    top, bottom = pp.broken_axis(fig, (90, 95), (0, 12), ratio=1)
    bottom.set_yticks([0, 4, 8, 12])
    x = np.arange(1, 11)
    acc = 90 + 4 * (1 - np.exp(-x / 3))
    err = 9 * np.exp(-x / 4)
    for ax in (top, bottom):
        ax.plot(x, acc, "o-", color=pp.FOCAL, ms=3)
        ax.plot(x, err, "s--", color=pp.NEUTRAL, ms=3)
    top.text(10, 91.5, "Accuracy", ha="right", va="bottom", color=pp.FOCAL,
             fontsize=plt.rcParams["legend.fontsize"])
    bottom.text(10, 4, "Error rate", ha="right", va="bottom", color=pp.NEUTRAL,
                fontsize=plt.rcParams["legend.fontsize"])
    bottom.set_xlabel("Epoch")
    fig.supylabel("Percent", fontsize=plt.rcParams["axes.labelsize"])


@recipe("Marginal plots (scatter + edge histograms)", aspect=1.0)
def marginal(fig):
    ax, top, right = pp.marginal_axes(fig)
    rng = np.random.default_rng(3)
    x = rng.normal(0, 1, 600)
    y = 0.5 * x + rng.normal(0, 0.8, 600)
    ax.scatter(x, y, s=3, color=pp.FOCAL, lw=0, alpha=0.6)
    top.hist(x, bins=30, color=pp.FOCAL, lw=0, alpha=0.7)
    right.hist(y, bins=30, color=pp.FOCAL, lw=0, alpha=0.7, orientation="horizontal")
    ax.set_xlabel("Reward model score")
    ax.set_ylabel("Human score")


@recipe("Facet grid (rows × columns of conditions)", width="full", aspect=0.5)
def facet_grid(fig):
    sizes, data = ["1B", "7B"], ["10%", "50%", "100%"]
    axes = fig.subplots(2, 3, sharex=True, sharey=True)
    for i, s in enumerate(sizes):
        for j, d in enumerate(data):
            ax = axes[i, j]
            r = 0.25 + 0.1 * i + 0.08 * j
            ax.plot(STEPS, _curve(r, 3 * i + j), color=pp.NEUTRAL, lw=1)
            ax.plot(STEPS, _curve(r * 1.4, 3 * i + j + 20), color=pp.FOCAL, lw=1.2)
            if i == 0:
                ax.set_title(f"data = {d}", loc="center")
            if j == 2:
                ax.yaxis.set_label_position("right")
                ax.set_ylabel(f"model = {s}", rotation=270, va="bottom")
            ax.grid(axis="y", color=pp.GRID, lw=0.5)
    fig.supxlabel("Tokens (B)", fontsize=plt.rcParams["axes.labelsize"])
    fig.supylabel("Accuracy (%)", fontsize=plt.rcParams["axes.labelsize"])

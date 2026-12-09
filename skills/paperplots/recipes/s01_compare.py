"""1. Compare numbers: bars and dots."""
import matplotlib.pyplot as plt
import numpy as np

import paperplots as pp
from _registry import recipe

MODELS = ["Base-A", "Base-B", "Base-C", "Ours"]


@recipe("Bar chart")
def bar_chart(fig):
    ax = fig.subplots()
    vals = [61.2, 64.8, 66.1, 71.4]
    colors = [pp.BENCHMARK[2]] * 3 + [pp.FOCAL]
    bars = ax.bar(MODELS, vals, color=colors, width=0.62)
    ax.bar_label(bars, fmt="%.1f", padding=2, fontsize=plt.rcParams["legend.fontsize"])
    ax.set_ylim(0, 80)                      # bars start at zero
    ax.set_ylabel("Accuracy (%)")
    ax.tick_params(axis="x", length=0)


@recipe("Grouped bar", width="full", aspect=0.32)
def grouped_bar(fig):
    ax = fig.subplots()
    groups = ["MMLU", "GSM8K", "HumanEval", "ARC-C"]
    series = {"Ours": [72.1, 64.3, 58.2, 81.0], "Base-A": [69.4, 58.1, 60.3, 78.2],
              "Base-B": [66.0, 61.7, 51.9, 79.5], "Base-C": [63.2, 52.4, 47.1, 74.8]}
    colors = [pp.FOCAL, pp.BENCHMARK[2], pp.BENCHMARK[3], pp.BENCHMARK[4]]
    pp.grouped_bars(ax, groups, series, focal="Ours", colors=colors)
    ax.set_ylabel("Accuracy (%)")
    ax.legend(ncols=4, loc="lower left", bbox_to_anchor=(0, 1.0))


@recipe("Stacked bar (parts of a total)", aspect=0.62)
def stacked_bar(fig):
    ax = fig.subplots()
    parts = {"Reasoning": [14, 11, 9, 5], "Format": [6, 7, 4, 3],
             "Knowledge": [9, 8, 8, 6]}
    colors = ["#3B4BA8", "#8794E0", "#C9CFF3"]
    left = np.zeros(len(MODELS))
    y = np.arange(len(MODELS))[::-1]
    for (name, v), c in zip(parts.items(), colors):
        bars = ax.barh(y, v, left=left, color=c, height=0.62, label=name,
                       edgecolor="white", linewidth=0.6)
        ax.bar_label(bars, labels=[str(x) if x >= 4 else "" for x in v],
                     label_type="center", color=pp._ink(c),
                     fontsize=plt.rcParams["xtick.labelsize"])
        left += v
    ax.set_yticks(y, MODELS)
    ax.set_xlabel("Errors per 100 problems")
    ax.tick_params(axis="y", length=0)
    ax.legend(ncols=3, loc="lower left", bbox_to_anchor=(0, 1.0),
              frameon=False, handlelength=0.9, columnspacing=0.9)


@recipe("Horizontal bar / leaderboard", aspect=0.8)
def horizontal_bar(fig):
    ax = fig.subplots()
    # Bars need a true zero: use them for ratio metrics (accuracy, pass@1).
    # Elo has no meaningful zero, so it belongs in a dot + CI plot (s08).
    names = ["Ours", "Base-F", "Base-E", "Base-D", "Base-C", "Base-B", "Base-A"]
    vals = np.array([71.4, 68.9, 66.0, 61.7, 57.2, 52.8, 47.5])
    order = np.argsort(vals)                    # best at the top
    y = np.arange(len(vals))
    colors = [pp.FOCAL if names[i] == "Ours" else pp.BENCHMARK[2] for i in order]
    bars = ax.barh(y, vals[order], color=colors, height=0.62)
    ax.bar_label(bars, labels=[f"{v:.1f}" for v in vals[order]], padding=2,
                 fontsize=plt.rcParams["xtick.labelsize"])
    ax.set_yticks(y, [names[i] for i in order])
    ax.set_xlim(0, 80)
    ax.set_xlabel("HumanEval pass@1 (%)")
    ax.tick_params(axis="y", length=0)


@recipe("Diverging bar (around 50 %)", aspect=0.72)
def diverging_bar(fig):
    ax = fig.subplots()
    tasks = ["Coding", "Math", "Writing", "Roleplay", "Extraction", "STEM"]
    win = np.array([68, 61, 54, 47, 43, 58])     # % preferred over human
    order = np.argsort(win)
    y = np.arange(len(win))
    d = win[order] - 50
    ax.barh(y, d, left=50, height=0.6,
            color=[pp.FOCAL if v > 0 else pp.BENCHMARK[2] for v in d])
    for yi, v, w in zip(y, d, win[order]):
        ax.text(50 + v + (1 if v > 0 else -1), yi, f"{w}%", va="center",
                ha="left" if v > 0 else "right", fontsize=plt.rcParams["xtick.labelsize"])
    ax.axvline(50, color=pp.TEXT, lw=0.8)
    ax.set_yticks(y, [tasks[i] for i in order])
    ax.set_xlim(30, 76)
    ax.set_xlabel("Win rate vs. human (%)")
    ax.tick_params(axis="y", length=0)


@recipe("Lollipop", aspect=0.8)
def lollipop(fig):
    ax = fig.subplots()
    # A stem is a length, so it needs a true zero, like a bar. Plot the gain
    # over a shared base model: zero means "no change" and signs stay honest.
    names = ["Ours", "Method-A", "Method-B", "Method-C", "Method-D", "Method-E"]
    gain = np.array([6.8, 4.1, 3.2, 1.5, -0.6, -2.3])
    y = np.arange(len(gain))[::-1]
    c = [pp.FOCAL if n == "Ours" else pp.NEUTRAL for n in names]
    ax.axvline(0, color=pp.TEXT, lw=0.7)
    ax.hlines(y, 0, gain, color=c, lw=1.2)
    ax.scatter(gain, y, color=c, s=22, zorder=3)
    fs = plt.rcParams["xtick.labelsize"]
    for v, yi in zip(gain, y):
        ax.text(v + (0.35 if v >= 0 else -0.35), yi, f"{v:+.1f}".replace("-", "\u2212"),
                va="center", ha="left" if v >= 0 else "right", fontsize=fs)
    ax.set_yticks(y, names)
    ax.set_xlim(-4.5, 8.5)
    ax.set_xlabel("Gain over base model (accuracy points)")
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)


@recipe("Cleveland dot plot", aspect=0.8)
def cleveland_dot(fig):
    ax = fig.subplots()
    tasks = ["BoolQ", "PIQA", "HellaSwag", "WinoGrande", "OBQA", "SIQA"]
    zero = np.array([71.2, 76.8, 62.3, 64.0, 44.1, 48.9])
    few = np.array([75.4, 78.1, 66.9, 69.7, 51.2, 50.3])
    y = np.arange(len(tasks))[::-1]
    ax.hlines(y, 40, 82, color=pp.GRID, lw=0.6, zorder=0)
    ax.scatter(zero, y, s=18, color="white", edgecolor=pp.NEUTRAL, lw=1, label="0-shot", zorder=3)
    ax.scatter(few, y, s=18, color=pp.FOCAL, label="5-shot", zorder=3)
    ax.set_yticks(y, tasks)
    ax.set_xlim(40, 82)
    ax.set_xlabel("Accuracy (%)")
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.legend(ncols=2, loc="lower left", bbox_to_anchor=(0, 1), handletextpad=0.2)


@recipe("Dumbbell (before / after)", aspect=0.8)
def dumbbell(fig):
    ax = fig.subplots()
    names = ["Law", "Medicine", "Physics", "History", "Ethics", "Econ."]
    before = [52.1, 58.3, 47.9, 66.2, 61.0, 55.4]
    after = [63.4, 66.0, 59.1, 68.0, 60.2, 63.9]
    pp.dumbbell(ax, names, before, after, labels=("Base", "Fine-tuned"))
    ax.xaxis.set_major_locator(plt.MultipleLocator(5))   # no 47.5, 52.5 ticks
    ax.set_xlabel("Accuracy (%)")
    ax.legend(ncols=2, loc="lower left", bbox_to_anchor=(0, 1), handletextpad=0.2)


@recipe("Slope chart (rank change)", aspect=0.95)
def slope_chart(fig):
    ax = fig.subplots()
    names = ["Ours", "Base-A", "Base-B", "Base-C", "Base-D"]
    left = np.array([62.0, 70.5, 66.0, 58.0, 54.0])     # in-distribution
    right = np.array([60.5, 51.0, 56.0, 47.5, 43.0])    # shifted
    fs = plt.rcParams["xtick.labelsize"]
    for n, a, b in zip(names, left, right):
        c, lw, z = (pp.FOCAL, 1.8, 3) if n == "Ours" else (pp.NEUTRAL, 0.9, 2)
        ax.plot([0, 1], [a, b], color=c, lw=lw, marker="o", ms=3, zorder=z)
        ax.text(-0.06, a, f"{n} {a:.0f}", ha="right", va="center", color=c, fontsize=fs)
        ax.text(1.06, b, f"{b:.0f} {n}", ha="left", va="center", color=c, fontsize=fs)
    ax.set_xlim(-0.75, 1.75)
    ax.set_ylim(40, 74)
    ax.set_xticks([0, 1], ["In-dist.", "Shifted"])
    ax.tick_params(axis="x", length=0)
    ax.yaxis.set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_visible(False)
    ax.set_title("Ours ranks 1st under shift", loc="center")


@recipe("Bar + error bar (n shown)")
def bar_errorbar(fig):
    ax = fig.subplots()
    runs = np.random.default_rng(0).normal([61, 64, 66, 71], 1.4, (5, 4))
    m, se = runs.mean(0), runs.std(0, ddof=1) / np.sqrt(len(runs))
    colors = [pp.BENCHMARK[2]] * 3 + [pp.FOCAL]
    ax.bar(MODELS, m, yerr=se, color=colors, width=0.62,
           error_kw=dict(ecolor=pp.TEXT, elinewidth=0.8, capsize=2))
    ax.set_ylim(0, 80)
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("mean ± s.e.m., n = 5 seeds", fontsize=plt.rcParams["legend.fontsize"])
    ax.tick_params(axis="x", length=0)


@recipe("Bar + raw points (every seed)")
def bar_raw_points(fig):
    ax = fig.subplots()
    rng = np.random.default_rng(1)
    runs = rng.normal([61, 64, 66, 71], 1.6, (5, 4))
    x = np.arange(4)
    colors = [pp.BENCHMARK[2]] * 3 + [pp.FOCAL]
    ax.bar(x, runs.mean(0), color=[pp.lighten(c, 0.55) for c in colors], width=0.62)
    for i in x:
        jit = rng.uniform(-0.14, 0.14, len(runs))
        ax.scatter(i + jit, runs[:, i], s=9, color=colors[i], edgecolor="white",
                   lw=0.3, zorder=3)
    ax.set_xticks(x, MODELS)
    ax.set_ylim(0, 80)
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("bar = mean; dots = 5 seeds", fontsize=plt.rcParams["legend.fontsize"])
    ax.tick_params(axis="x", length=0)

"""11. The data plots among "method figures": timelines and set overlaps.
(Architecture, pipeline, flowchart, teaser and concept figures are
diagrams, not plots: draw them in TikZ / a vector editor, not here.)"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle

import paperplots as pp
from _registry import recipe


@recipe("Timeline (releases)", width="full", aspect=0.3)
def timeline(fig):
    ax = fig.subplots()
    events = [(2017.5, "Transformer"), (2018.8, "BERT"), (2019.1, "GPT-2"),
              (2020.4, "GPT-3"), (2022.2, "Chinchilla"), (2022.9, "ChatGPT"),
              (2023.2, "LLaMA"), (2024.4, "Ours")]
    ax.axhline(0, color=pp.TEXT, lw=0.8, zorder=1)
    fs = plt.rcParams["legend.fontsize"]
    for k, (t, name) in enumerate(events):
        h = [0.9, -0.9, 0.5, -0.5][k % 4]
        c = pp.FOCAL if name == "Ours" else pp.TEXT
        ax.vlines(t, 0, h, color=pp.NEUTRAL if name != "Ours" else pp.FOCAL, lw=0.6)
        ax.plot(t, 0, "o", color=c, ms=3.5, zorder=3)
        ax.text(t, h + (0.06 if h > 0 else -0.06), name, ha="center",
                va="bottom" if h > 0 else "top", color=c, fontsize=fs,
                weight="bold" if name == "Ours" else "normal")
    ax.set_ylim(-1.35, 1.35)
    ax.set_xlim(2017, 2025)
    ax.set_xticks(range(2017, 2026))
    ax.yaxis.set_visible(False)
    ax.spines["left"].set_visible(False)
    # year ticks on the time line itself, so each event reads off a year
    ax.vlines(range(2017, 2026), -0.07, 0.07, color=pp.TEXT, lw=0.8, zorder=1)
    ax.spines["bottom"].set_color(pp.GRID)


@recipe("Venn diagram (2-3 sets)", aspect=1.0)
def venn(fig):
    ax = fig.subplots()
    sets = [("Solved by A", (-0.55, 0.3), pp.NEUTRAL),
            ("Solved by B", (0.55, 0.3), "#E69F00"),
            ("Solved by Ours", (0, -0.6), pp.FOCAL)]
    for name, (x, y), c in sets:
        ax.add_patch(Circle((x, y), 1.0, fc=c, alpha=0.22, ec=c, lw=1))
    fs = plt.rcParams["legend.fontsize"]
    ax.text(-1.0, 1.42, sets[0][0], ha="center", fontsize=fs)
    ax.text(1.0, 1.42, sets[1][0], ha="center", fontsize=fs)
    ax.text(0, -1.78, sets[2][0], ha="center", va="top", color=pp.FOCAL, fontsize=fs)
    counts = {(-1.0, 0.55): 41, (1.0, 0.55): 33, (0, -1.15): 58, (0, 0.62): 12,
              (-0.62, -0.38): 27, (0.62, -0.38): 19, (0, -0.05): 104}
    for (x, y), n in counts.items():
        ax.text(x, y, str(n), ha="center", va="center")
    ax.set_xlim(-1.75, 1.75)
    ax.set_ylim(-1.95, 1.65)
    ax.set_aspect("equal")
    ax.axis("off")


@recipe("UpSet plot (many sets)", width="full", aspect=0.45)
def upset(fig):
    sets = ["Ours", "Base-A", "Base-B", "Base-C"]
    combos = [((0, 1, 2, 3), 210), ((0,), 64), ((0, 1), 51), ((0, 1, 2), 40),
              ((1, 2, 3), 22), ((2,), 18), ((0, 3), 15), ((1,), 9), ((3,), 6)]
    gs = fig.add_gridspec(2, 2, height_ratios=[2, 1.2], width_ratios=[1, 4])
    ax_bar = fig.add_subplot(gs[0, 1])
    ax_mat = fig.add_subplot(gs[1, 1], sharex=ax_bar)
    ax_set = fig.add_subplot(gs[1, 0], sharey=ax_mat)
    x = np.arange(len(combos))
    sizes = [n for _, n in combos]
    bars = ax_bar.bar(x, sizes, color=[pp.FOCAL if 0 in c and len(c) == 1 else pp.TEXT
                                       for c, _ in combos], width=0.6)
    ax_bar.bar_label(bars, padding=1.5, fontsize=plt.rcParams["xtick.labelsize"])
    ax_bar.set_ylabel("Problems solved")
    ax_bar.tick_params(axis="x", bottom=False, labelbottom=False)
    ys = np.arange(len(sets))[::-1]
    for i, (c, _) in enumerate(combos):
        on = [ys[s] for s in c]
        ax_mat.scatter([i] * len(sets), ys, s=16, color="#DDDDDD", zorder=1)
        ax_mat.scatter([i] * len(on), on, s=16, color=pp.TEXT, zorder=2)
        if len(on) > 1:
            ax_mat.vlines(i, min(on), max(on), color=pp.TEXT, lw=1.2)
    ax_mat.set_ylim(-0.6, len(sets) - 0.4)
    ax_mat.axis("off")
    totals = [sum(n for c, n in combos if s in c) for s in range(len(sets))]
    ax_set.barh(ys, totals, color=pp.NEUTRAL, height=0.5)
    ax_set.invert_xaxis()
    ax_set.set_yticks(ys, sets)
    ax_set.yaxis.tick_right()
    ax_set.tick_params(axis="y", length=0)
    ax_set.spines[["left"]].set_visible(False)
    ax_set.spines["right"].set_visible(False)
    ax_set.set_xlabel("Set size")
    ax_set.set_xticks([0, 200])

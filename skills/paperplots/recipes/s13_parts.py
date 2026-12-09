"""13. Parts of a whole."""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

import paperplots as pp
from _registry import recipe


@recipe("Donut (few parts only)", aspect=0.85)
def donut(fig):
    ax = fig.subplots()
    parts = {"Correct": 62, "Format error": 14, "Wrong answer": 24}
    cols = [pp.FOCAL, "#AEB9F7", "#C9C9C9"]
    wedges, _ = ax.pie(parts.values(), colors=cols, startangle=90, counterclock=False,
                       wedgeprops=dict(width=0.35, ec="white", lw=1.5))
    for w, (n, v) in zip(wedges, parts.items()):
        ang = np.deg2rad((w.theta1 + w.theta2) / 2)
        x, y = np.cos(ang), np.sin(ang)
        ax.annotate(f"{n} {v}%", (0.83 * x, 0.83 * y), xytext=(1.25 * x, 1.2 * y),
                    ha="left" if x > 0 else "right", va="center",
                    fontsize=plt.rcParams["legend.fontsize"],
                    arrowprops=dict(arrowstyle="-", color=pp.NEUTRAL, lw=0.5))
    ax.text(0, 0, "n = 500", ha="center", va="center")
    ax.set_xlim(-2.1, 2.1)
    ax.set_aspect("equal")


@recipe("Waffle chart (percent as squares)", aspect=0.75)
def waffle(fig):
    ax = fig.subplots()
    parts = {"Helpful": 58, "Neutral": 27, "Harmful": 15}
    cols = [pp.FOCAL, "#C9C9C9", "#E8A48C"]
    cells = np.repeat(np.arange(len(parts)), list(parts.values()))
    for k, c in enumerate(cells):
        col, row = divmod(k, 10)
        ax.add_patch(Rectangle((col, row), 0.88, 0.88, fc=cols[c], ec="none"))
    for (n, v), c in zip(parts.items(), cols):
        ax.bar(0, 0, color=c, label=f"{n} {v}%")
    ax.set_xlim(-0.1, 10)
    ax.set_ylim(-0.1, 10)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.legend(loc="center left", bbox_to_anchor=(1.0, 0.5), handlelength=0.8)


@recipe("Stacked 100 % bar (shares across groups)", width="full", aspect=0.3)
def stacked_100(fig):
    ax = fig.subplots()
    models = ["Ours", "Base-A", "Base-B", "Base-C"]
    shares = np.array([[71, 18, 11], [55, 25, 20], [48, 22, 30], [40, 30, 30]], float)
    names = ["Correct", "Partially correct", "Wrong"]
    cols = [pp.FOCAL, "#AEB9F7", "#C9C9C9"]
    y = np.arange(len(models))[::-1]
    left = np.zeros(len(models))
    for k, (n, c) in enumerate(zip(names, cols)):
        bars = ax.barh(y, shares[:, k], left=left, color=c, height=0.62, label=n,
                       edgecolor="white", lw=0.6)
        ax.bar_label(bars, labels=[f"{v:.0f}%" for v in shares[:, k]], label_type="center",
                     color=pp._ink(c), fontsize=plt.rcParams["xtick.labelsize"])
        left += shares[:, k]
    ax.set_yticks(y, models)
    ax.set_xlim(0, 100)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0f}%"))
    ax.tick_params(axis="y", length=0)
    ax.legend(ncols=3, loc="lower left", bbox_to_anchor=(0, 1))


@recipe("Marimekko (width = size, height = share)", width="full", aspect=0.42)
def marimekko(fig):
    ax = fig.subplots()
    domains = {"Web": 45, "Code": 25, "Books": 18, "Science": 12}     # width: % of data
    langs = np.array([[70, 20, 10], [90, 6, 4], [60, 25, 15], [85, 10, 5]], float)
    names = ["English", "European", "Asian"]
    cols = ["#3B4BA8", "#8794E0", "#C9CFF3"]
    x = 0
    for (d, w), row in zip(domains.items(), langs):
        bottom = 0
        for v, c in zip(row, cols):
            ax.add_patch(Rectangle((x, bottom), w, v, fc=c, ec="white", lw=1))
            if v >= 8 and w >= 12:
                ax.text(x + w / 2, bottom + v / 2, f"{v:.0f}%", ha="center", va="center",
                        color=pp._ink(c), fontsize=plt.rcParams["xtick.labelsize"])
            bottom += v
        ax.text(x + w / 2, -3, f"{d}\n{w}% of data", ha="center", va="top",
                fontsize=plt.rcParams["legend.fontsize"])
        x += w
    for n, c in zip(names, cols):
        ax.bar(0, 0, color=c, label=n)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.set_xticks([])
    ax.spines["bottom"].set_visible(False)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0f}%"))
    ax.set_ylabel("Language share")
    ax.legend(ncols=3, loc="lower left", bbox_to_anchor=(0, 1))

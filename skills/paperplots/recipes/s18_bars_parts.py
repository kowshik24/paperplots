"""18. More bars, parts and links: Pareto chart, waterfall, bullet, interval,
pyramid, Likert, icicle, arc diagram."""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Arc, Patch

import paperplots as pp
from _registry import recipe


@recipe("Pareto chart (sorted bars + cumulative %)", aspect=0.75)
def pareto_chart(fig):
    ax = fig.subplots()
    cats = ["Wrong\nformat", "Halluc.", "Off by\none", "Unit\nerror", "Refusal", "Other"]
    n = np.array([142, 96, 51, 28, 17, 12])          # already sorted, largest first
    x = np.arange(len(n))
    ax.bar(x, n, color=[pp.FOCAL] * 2 + ["#B9B9B9"] * 4, width=0.7)
    ax.set_xticks(x, cats)
    ax.set_ylabel("Errors (count)")
    ax.set_ylim(0, n.sum() * 0.5)
    ax2 = ax.twinx()                                  # the one place a 2nd axis is standard
    cum = 100 * n.cumsum() / n.sum()
    ax2.plot(x, cum, color=pp.TEXT, marker="o", ms=3, lw=1)
    ax2.axhline(80, color=pp.NEUTRAL, lw=0.7, ls="--")
    ax2.set_ylim(0, 100)
    ax2.set_ylabel("Cumulative share (%)")
    ax2.spines["right"].set_visible(True)
    ax2.text(len(n) - 0.6, 78, "80 %", ha="right", va="top", color=pp.NEUTRAL,
             fontsize=plt.rcParams["legend.fontsize"])


@recipe("Waterfall (how gains add up)", aspect=0.75)
def waterfall(fig):
    ax = fig.subplots()
    steps = [("Base", 61.2, "total"), ("+retrieval", 4.1, "delta"), ("+rerank", 1.8, "delta"),
             ("+CoT", 0.9, "delta"), ("4-bit", -0.7, "delta"), ("Final", None, "total")]
    level, x = 0.0, np.arange(len(steps))
    fs = plt.rcParams["legend.fontsize"]
    for xi, (name, v, kind) in zip(x, steps):
        if kind == "total":
            level = v if v is not None else level
            # totals as level marks, not bars: a bar from a non-zero axis would lie
            ax.hlines(level, xi - 0.35, xi + 0.35, color=pp.TEXT, lw=2.2)
            ax.text(xi, level + 0.25, f"{level:.1f}", ha="center", va="bottom", fontsize=fs)
        else:
            c = pp.FOCAL if v > 0 else "#D55E00"
            ax.bar(xi, v, bottom=level, width=0.7, color=c, lw=0)
            ax.text(xi, level + max(v, 0) + 0.25, f"{v:+.1f}".replace("-", "−"), ha="center",
                    va="bottom", fontsize=fs, color=c)
            ax.hlines(level + v, xi + 0.35, xi + 0.65, color=pp.NEUTRAL, lw=0.6, ls=":")
            level += v
    ax.hlines(61.2, 0.35, 0.65, color=pp.NEUTRAL, lw=0.6, ls=":")
    ax.set_xticks(x, [s[0] for s in steps])
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(60, 68.5)


@recipe("Bullet graph (value vs target)", width="full", aspect=0.26)
def bullet(fig):
    ax = fig.subplots()
    rows = [("Accuracy", 78, 85), ("Coverage", 91, 90), ("Calibration (1−ECE)", 88, 95),
            ("Faithfulness", 64, 75)]
    bands = [(0, 60, "#E6E6E6"), (60, 80, "#D0D0D0"), (80, 100, "#B9B9B9")]
    y = np.arange(len(rows))[::-1]
    for yi, (name, v, target) in zip(y, rows):
        for lo, hi, c in bands:
            ax.barh(yi, hi - lo, left=lo, height=0.7, color=c, lw=0)
        ax.barh(yi, v, height=0.28, color=pp.FOCAL if v >= target else pp.TEXT, lw=0)
        ax.vlines(target, yi - 0.28, yi + 0.28, color="#D55E00", lw=1.8)
    ax.set_yticks(y, [r[0] for r in rows])
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Score (%)")
    ax.legend(handles=[Patch(color=pp.FOCAL, label="meets target"),
                       Patch(color=pp.TEXT, label="below target"),
                       plt.Line2D([], [], color="#D55E00", lw=1.8, label="target"),
                       Patch(color="#D0D0D0", label="poor / fair / good bands")],
              ncols=4, loc="lower left", bbox_to_anchor=(0, 1))


@recipe("Interval chart (floating min–max bars)", aspect=0.8)
def interval_chart(fig):
    ax = fig.subplots()
    rng = np.random.default_rng(7)
    names = ["Ours", "Base-A", "Base-B", "Base-C", "Base-D"]
    centre = np.array([72, 68, 66, 61, 58])
    spread = np.array([3, 9, 6, 12, 7])
    runs = centre[:, None] + rng.uniform(-1, 1, (5, 10)) * spread[:, None]
    lo, hi, med = runs.min(1), runs.max(1), np.median(runs, 1)
    y = np.arange(len(names))[::-1]
    for yi, n, a, b, m in zip(y, names, lo, hi, med):
        c = pp.FOCAL if n == "Ours" else "#B9B9B9"
        ax.barh(yi, b - a, left=a, height=0.45, color=c, lw=0)
        ax.vlines(m, yi - 0.3, yi + 0.3, color=pp.TEXT, lw=1.2)
    ax.set_yticks(y, names)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(np.floor(lo.min()) - 2, np.ceil(hi.max()) + 2)
    ax.set_xlabel("Accuracy across 10 prompt templates (%)")
    ax.set_title("bar = min to max, tick = median", fontsize=plt.rcParams["legend.fontsize"],
                 loc="left")


@recipe("Population pyramid (two-sided bars)", aspect=0.85)
def pyramid(fig):
    ax = fig.subplots()
    bins = ["0–50", "50–100", "100–200", "200–400", "400–800", "800+"]
    human = np.array([8, 19, 31, 25, 12, 5])
    model = np.array([2, 9, 22, 34, 23, 10])
    y = np.arange(len(bins))
    ax.barh(y, -human, color="#B9B9B9", height=0.7, label="Human")
    ax.barh(y, model, color=pp.FOCAL, height=0.7, label="Model")
    ax.axvline(0, color=pp.TEXT, lw=0.7)
    ax.set_yticks(y, bins)
    ax.set_ylabel("Response length (tokens)")
    ticks = [-30, -20, -10, 0, 10, 20, 30]
    ax.set_xticks(ticks, [str(abs(t)) for t in ticks])
    ax.set_xlim(-38, 38)
    ax.set_xlabel("Share of responses (%)")
    ax.tick_params(axis="y", length=0)
    fs = plt.rcParams["legend.fontsize"]
    ax.text(-37, len(bins) - 0.4, "Human", color=pp.NEUTRAL, fontsize=fs, va="center")
    ax.text(37, len(bins) - 0.4, "Model", color=pp.FOCAL, fontsize=fs, va="center", ha="right")
    ax.set_ylim(-0.6, len(bins) - 0.1)


@recipe("Diverging Likert bar (human ratings)", width="full", aspect=0.3)
def likert(fig):
    ax = fig.subplots()
    qs = ["Fluent", "Helpful", "Factually correct", "Concise", "Safe"]
    P = np.array([[2, 5, 10, 38, 45], [4, 9, 17, 40, 30], [9, 15, 22, 33, 21],
                  [12, 20, 25, 28, 15], [1, 3, 8, 30, 58]], float)
    labels = ["Strongly disagree", "Disagree", "Neutral", "Agree", "Strongly agree"]
    colors = ["#D55E00", "#F0B48C", "#D9D9D9", pp.lighten(pp.FOCAL, 0.45), pp.FOCAL]
    order = np.argsort(P[:, 3] + P[:, 4])            # most agreement on top
    P, qs = P[order], [qs[i] for i in order]
    start = -(P[:, 0] + P[:, 1] + P[:, 2] / 2)        # neutral split across zero
    y = np.arange(len(qs))
    for k in range(5):
        ax.barh(y, P[:, k], left=start, color=colors[k], height=0.65, lw=0, label=labels[k])
        start = start + P[:, k]
    ax.axvline(0, color=pp.TEXT, lw=0.7)
    ticks = [-60, -40, -20, 0, 20, 40, 60, 80]
    ax.set_xticks(ticks, [f"{abs(t)}" for t in ticks])
    ax.set_xlim(-60, 92)
    ax.set_yticks(y, qs)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("Share of ratings (%), n = 200 per question")
    ax.legend(ncols=5, loc="lower left", bbox_to_anchor=(0, 1), handlelength=1.0)


@recipe("Icicle (rectangle hierarchy)", width="full", aspect=0.3)
def icicle(fig):
    ax = fig.subplots()
    tree = {"Web": {"English": 30, "Multilingual": 15}, "Code": {"Python": 12, "Other": 10},
            "Books": {"Fiction": 8, "Non-fiction": 9}, "Science": {"Papers": 10, "Math": 6}}
    total = sum(sum(v.values()) for v in tree.values())
    base = [pp.FOCAL, "#E69F00", "#009E73", "#CC79A7"]
    fs = plt.rcParams["legend.fontsize"]
    ax.barh(2, 1, left=0, height=0.95, color="#D9D9D9", lw=0)
    ax.text(0.5, 2, f"All data ({total}B tokens)", ha="center", va="center", fontsize=fs)
    x = 0.0
    for (name, kids), c in zip(tree.items(), base):
        w = sum(kids.values()) / total
        ax.barh(1, w, left=x, height=0.95, color=c, ec="white", lw=1)
        ax.text(x + w / 2, 1, name, ha="center", va="center", color=pp._ink(c), fontsize=fs)
        xx = x
        for kid, v in kids.items():
            kw = v / total
            kc = pp.lighten(c, 0.45)
            ax.barh(0, kw, left=xx, height=0.95, color=kc, ec="white", lw=1)
            if kw > 0.05:
                ax.text(xx + kw / 2, 0, kid, ha="center", va="center", color=pp._ink(kc),
                        fontsize=fs)
            xx += kw
        x += w
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.5, 2.5)
    ax.axis("off")


@recipe("Arc diagram (links along a line)", width="full", aspect=0.32)
def arc_diagram(fig):
    ax = fig.subplots()
    toks = "The keys to the cabinet that I bought last year are on the table".split()
    links = [(1, 10, 0.9), (0, 1, 0.4), (3, 4, 0.4), (5, 4, 0.6), (7, 6, 0.5),
             (9, 8, 0.4), (11, 13, 0.4), (12, 13, 0.5)]           # (from, to, weight)
    assert max(max(a, b) for a, b, _ in links) < len(toks)
    x = np.arange(len(toks))
    for a, b, w in links:
        c = pp.FOCAL if (a, b) == (1, 10) else pp.NEUTRAL
        ax.add_patch(Arc(((a + b) / 2, 0), abs(b - a), abs(b - a) * 0.9, theta1=0, theta2=180,
                         color=c, lw=0.6 + 2.5 * w))
    ax.scatter(x, np.zeros_like(x), s=10, color=pp.TEXT, zorder=3)
    for xi, t in zip(x, toks):
        ax.text(xi, -0.35, t, ha="center", va="top", fontsize=plt.rcParams["legend.fontsize"],
                color=pp.FOCAL if xi in (1, 10) else pp.TEXT)
    ax.set_xlim(-0.6, len(toks) - 0.4)
    ax.set_ylim(-1.4, 4.9)
    ax.axis("off")
    ax.text(-0.6, 4.6, "arc width = attention weight (layer 9, head 3); blue: subject–verb agreement",
            fontsize=plt.rcParams["legend.fontsize"], color=pp.NEUTRAL)

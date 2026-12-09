"""5. Two variables: the scatter family."""
import matplotlib.pyplot as plt
import numpy as np

import paperplots as pp
from _registry import recipe


@recipe("Scatter")
def scatter(fig):
    ax = fig.subplots()
    rng = np.random.default_rng(0)
    x = rng.uniform(0, 1, 150)
    y = np.clip(0.15 + 0.6 * x + rng.normal(0, 0.1, 150), 0, 1)   # accuracy lives in [0, 1]
    ax.scatter(x, y, s=8, color=pp.FOCAL, alpha=0.7, lw=0)
    ax.set_xlabel("Retrieval recall")
    ax.set_ylabel("Answer accuracy")


@recipe("Scatter + y = x line (predicted vs true)", aspect=0.95)
def identity(fig):
    ax = fig.subplots()
    rng = np.random.default_rng(1)
    t = rng.uniform(0, 10, 120)
    p = t + rng.normal(0, 0.6, 120)
    mae = np.abs(p - t).mean()
    pp.identity_scatter(ax, t, p, text=f"MAE = {mae:.2f}", color=pp.FOCAL)
    ax.set_xlabel("True energy (eV)")
    ax.set_ylabel("Predicted energy (eV)")


@recipe("Scatter + regression line (with r)")
def regression(fig):
    ax = fig.subplots()
    rng = np.random.default_rng(2)
    x = rng.uniform(40, 90, 40)
    y = 0.8 * x + 8 + rng.normal(0, 5, 40)
    b, a = np.polyfit(x, y, 1)
    r = np.corrcoef(x, y)[0, 1]
    # bootstrap band for the fitted line
    xx = np.linspace(x.min(), x.max(), 100)
    boots = []
    for _ in range(500):
        i = rng.integers(0, len(x), len(x))
        bb, aa = np.polyfit(x[i], y[i], 1)
        boots.append(aa + bb * xx)
    lo, hi = np.percentile(boots, [2.5, 97.5], axis=0)
    ax.fill_between(xx, lo, hi, color=pp.lighten(pp.FOCAL, 0.7), lw=0)
    ax.plot(xx, a + b * xx, color=pp.FOCAL)
    ax.scatter(x, y, s=10, color=pp.TEXT, lw=0)
    ax.text(0.04, 0.95, f"$r$ = {r:.2f}, $n$ = {len(x)}", transform=ax.transAxes,
            va="top", fontsize=plt.rcParams["legend.fontsize"])
    ax.set_xlabel("Benchmark A (%)")
    ax.set_ylabel("Benchmark B (%)")


@recipe("Bubble chart (size = third variable)", aspect=0.8)
def bubble(fig):
    ax = fig.subplots()
    names = ["A-1B", "A-7B", "B-3B", "B-13B", "C-70B", "Ours-7B"]
    cost = np.array([0.2, 1.1, 0.5, 2.3, 9.0, 1.0])
    acc = np.array([41, 58, 49, 63, 71, 66])
    params = np.array([1, 7, 3, 13, 70, 7])
    c = [pp.FOCAL if n.startswith("Ours") else pp.NEUTRAL for n in names]
    ax.scatter(cost, acc, s=params * 4 + 6, color=c, alpha=0.6, edgecolor="white", lw=0.5)
    for n, x, y, p in zip(names, cost, acc, params):
        r = np.sqrt((p * 4 + 6) / np.pi)
        ax.annotate(n, (x, y), xytext=(r + 2, 0), textcoords="offset points",
                    va="center", fontsize=plt.rcParams["xtick.labelsize"])
    ax.set_xscale("log")
    ax.set_xlim(0.1, 30)
    ax.set_ylim(35, 78)
    ax.set_xlabel("Inference cost ($ / 1k queries, log)")
    ax.set_ylabel("Accuracy (%)")
    for p in (7, 70):
        ax.scatter([], [], s=p * 4 + 6, color=pp.NEUTRAL, alpha=0.6, label=f"{p}B")
    ax.legend(title="Params", loc="lower right", labelspacing=1.0, borderpad=0.8)


@recipe("Pareto / trade-off plot", aspect=0.8)
def pareto(fig):
    ax = fig.subplots()
    rng = np.random.default_rng(3)
    lat = rng.uniform(5, 60, 18)
    acc = 60 + 12 * np.log(lat / 5) / np.log(12) + rng.normal(0, 2.5, 18)
    ours_lat = np.array([6, 12, 22, 40])
    ours_acc = np.array([67, 71.5, 74, 75.5])
    ax.scatter(lat, acc, s=12, color=pp.NEUTRAL, lw=0, label="Baselines")
    idx = pp.pareto_front(lat, acc)               # the frontier Ours has to beat
    ax.step(lat[idx], acc[idx], where="post", color=pp.NEUTRAL, lw=0.8, ls="--",
            label="Baseline frontier")
    ax.plot(ours_lat, ours_acc, "o-", color=pp.FOCAL, ms=4, label="Ours")
    ax.set_xlabel("Latency (ms)")
    ax.set_ylabel("Accuracy (%)")
    ax.legend(loc="lower right")
    ax.text(0.01, 0.99, "better: ← and ↑", transform=ax.transAxes, va="top",
            color=pp.NEUTRAL, fontsize=plt.rcParams["legend.fontsize"])


@recipe("Labelled scatter (names beside dots)", aspect=0.8)
def labelled_scatter(fig):
    ax = fig.subplots()
    pts = {"Model-A": (62, 71), "Model-B": (55, 60), "Model-C": (58, 52),
           "Model-D": (68, 64), "Ours": (73, 75), "Model-E": (49, 57)}
    offs = {"Model-C": (4, -6), "Model-E": (4, -6)}
    for n, (x, y) in pts.items():
        c = pp.FOCAL if n == "Ours" else pp.TEXT
        ax.scatter(x, y, s=16, color=c, zorder=3)
        ax.annotate(n, (x, y), xytext=offs.get(n, (4, 3)), textcoords="offset points",
                    color=c, fontsize=plt.rcParams["xtick.labelsize"])
    ax.set_xlim(45, 82)
    ax.set_ylim(48, 79)
    ax.set_xlabel("Reasoning score")
    ax.set_ylabel("Coding score")


@recipe("Hexbin (many points)", aspect=0.85)
def hexbin(fig):
    ax = fig.subplots()
    rng = np.random.default_rng(4)
    x = rng.normal(0, 1, 50_000)
    y = 0.6 * x + rng.normal(0, 0.8, 50_000)
    hb = ax.hexbin(x, y, gridsize=35, cmap="Blues", bins="log", mincnt=1, lw=0.1)
    cb = fig.colorbar(hb, ax=ax, pad=0.02)
    cb.set_label("Count (log)")
    cb.outline.set_visible(False)
    ax.set_xlabel("Reward model score")
    ax.set_ylabel("Human rating (z)")


@recipe("2D density contour", aspect=0.85)
def density_contour(fig):
    ax = fig.subplots()
    rng = np.random.default_rng(5)
    a = rng.multivariate_normal([0, 0], [[1, 0.6], [0.6, 1]], 3000)
    b = rng.multivariate_normal([2.2, 1.5], [[0.5, 0], [0, 0.5]], 3000)
    xx, yy = np.mgrid[-3.5:4.5:120j, -3.5:4:120j]
    for pts, c, n in [(a, pp.NEUTRAL, "Base"), (b, pp.FOCAL, "Ours")]:
        bw = 0.3
        z = np.zeros(xx.shape)
        for px, py in pts[::6]:
            z += np.exp(-((xx - px) ** 2 + (yy - py) ** 2) / (2 * bw ** 2))
        z /= z.max()
        ax.contour(xx, yy, z, levels=[0.1, 0.3, 0.6, 0.9], colors=[c], linewidths=0.8)
        ax.plot([], [], color=c, label=n)
    ax.set_xlabel("PC 1")
    ax.set_ylabel("PC 2")
    ax.legend(loc="upper left")


@recipe("Pair plot / scatter matrix", width="full", aspect=0.62)
def pair_plot(fig):
    rng = np.random.default_rng(6)
    names = ["Loss", "Acc.", "ECE", "Length"]
    z = rng.normal(size=(300, 4))
    X = z @ np.array([[1, -0.7, 0.4, 0.1], [0, 0.7, -0.2, 0.3],
                      [0, 0, 0.8, 0.2], [0, 0, 0, 0.9]])
    k = len(names)
    axes = fig.subplots(k, k)
    for i in range(k):
        for j in range(k):
            ax = axes[i, j]
            if i == j:
                ax.hist(X[:, i], bins=20, color=pp.FOCAL, lw=0)
                ax.set_yticks([])
            elif i > j:
                ax.scatter(X[:, j], X[:, i], s=1.5, color=pp.TEXT, lw=0, alpha=0.6)
            else:
                r = np.corrcoef(X[:, j], X[:, i])[0, 1]
                ax.text(0.5, 0.5, f"{r:+.2f}".replace("-", "−"), transform=ax.transAxes,
                        ha="center", va="center", color=pp.FOCAL if abs(r) > 0.3 else pp.NEUTRAL)
                ax.axis("off")
            if i < k - 1:
                ax.tick_params(labelbottom=False)
            else:
                ax.set_xlabel(names[j])
            if j > 0:
                ax.tick_params(labelleft=False)
            else:
                ax.set_ylabel(names[i])


@recipe("Bland-Altman (agreement)", aspect=0.8)
def bland_altman(fig):
    ax = fig.subplots()
    rng = np.random.default_rng(7)
    truth = rng.uniform(20, 80, 80)
    a = truth + rng.normal(0.8, 2.5, 80)       # method A
    b = truth + rng.normal(0, 1.5, 80)         # method B
    mean, diff = (a + b) / 2, a - b
    md, sd = diff.mean(), diff.std(ddof=1)
    ax.scatter(mean, diff, s=9, color=pp.FOCAL, lw=0)
    for y, lab, ls in [(md, f"mean {md:+.1f}", "-"), (md + 1.96 * sd, f"+1.96 SD {md + 1.96 * sd:+.1f}", "--"),
                       (md - 1.96 * sd, f"−1.96 SD {md - 1.96 * sd:+.1f}", "--")]:
        ax.axhline(y, color=pp.TEXT, lw=0.7, ls=ls)
        ax.text(1.01, y, lab.replace("-", "−"), transform=ax.get_yaxis_transform(),
                va="center", fontsize=plt.rcParams["xtick.labelsize"])
    ax.set_xlabel("Mean of A and B")
    ax.set_ylabel("A − B")

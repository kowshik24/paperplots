"""2. Show spread: distributions."""
import matplotlib.pyplot as plt
import numpy as np

import paperplots as pp
from _registry import recipe

RNG = np.random.default_rng(0)
GROUPS = ["Base-A", "Base-B", "Ours"]


def _three():
    rng = np.random.default_rng(0)
    return [rng.normal(0.62, 0.08, 40), rng.normal(0.66, 0.06, 40),
            rng.normal(0.73, 0.05, 40)]


@recipe("Histogram")
def histogram(fig):
    ax = fig.subplots()
    x = np.random.default_rng(0).gamma(4, 30, 2000)          # response length
    ax.hist(x, bins=40, color=pp.FOCAL, edgecolor="white", linewidth=0.3)
    ax.axvline(np.median(x), color=pp.TEXT, lw=0.8, ls="--")
    ax.annotate(f"median {np.median(x):.0f}", (np.median(x), 1), xycoords=("data", "axes fraction"),
                xytext=(3, -2), textcoords="offset points", va="top",
                fontsize=plt.rcParams["legend.fontsize"])
    ax.set_xlabel("Response length (tokens)")
    ax.set_ylabel("Count")


@recipe("Log-scale histogram (long tail)")
def log_histogram(fig):
    ax = fig.subplots()
    x = np.random.default_rng(1).lognormal(4, 1.3, 20000)
    bins = np.logspace(0, np.log10(x.max()), 45)              # log-spaced bins
    pp.ramp_hist(ax, x, bins, log=True)
    ax.set_xscale("log")
    ax.set_xlabel("Document length (tokens, log)")
    ax.set_ylabel("Count (log)")


@recipe("Density / KDE")
def density_kde(fig):
    ax = fig.subplots()
    grid = np.linspace(0.3, 1.0, 300)
    top = 0
    for d, n, c in zip(_three(), GROUPS, [pp.NEUTRAL, "#E69F00", pp.FOCAL]):
        y = pp.kde(d, grid)
        top = max(top, y.max())
        ax.fill_between(grid, y, color=c, alpha=0.25, lw=0)
        ax.plot(grid, y, color=c, lw=1.2, label=n)
    ax.set_ylim(0, top * 1.06)            # legend sits above: no headroom needed
    ax.legend(ncols=3, loc="lower left", bbox_to_anchor=(0, 1))
    ax.set_xlabel("Score")
    ax.set_ylabel("Density")


@recipe("Box plot")
def box_plot(fig):
    ax = fig.subplots()
    data = _three()
    bp = ax.boxplot(data, widths=0.5, patch_artist=True, showfliers=True,
                    medianprops=dict(color=pp.TEXT, lw=1.2),
                    flierprops=dict(marker="o", ms=2.5, mfc=pp.NEUTRAL, mec="none"))
    for patch, n in zip(bp["boxes"], GROUPS):
        patch.set(facecolor=pp.lighten(pp.FOCAL, 0.6) if n == "Ours" else "#E4E4E4",
                  edgecolor=pp.TEXT, linewidth=0.6)
    ax.set_xticks([1, 2, 3], GROUPS)
    ax.set_ylabel("Score")
    ax.set_title("box = IQR, whiskers = 1.5 IQR", fontsize=plt.rcParams["legend.fontsize"])


@recipe("Violin")
def violin(fig):
    ax = fig.subplots()
    data = _three()
    parts = ax.violinplot(data, showextrema=False, widths=0.75)
    for b, n in zip(parts["bodies"], GROUPS):
        b.set(facecolor=pp.FOCAL if n == "Ours" else pp.NEUTRAL, alpha=0.35, lw=0)
    q1, med, q3 = np.percentile(data, [25, 50, 75], axis=1)
    x = np.arange(1, 4)
    ax.vlines(x, q1, q3, color=pp.TEXT, lw=3)
    ax.scatter(x, med, color="white", s=8, zorder=3)
    ax.set_xticks(x, GROUPS)
    ax.set_ylabel("Score")


@recipe("Strip / jitter plot (small n)")
def strip_plot(fig):
    ax = fig.subplots()
    rng = np.random.default_rng(2)
    data = [rng.normal(m, 0.05, 8) for m in (0.62, 0.66, 0.73)]
    for i, (d, n) in enumerate(zip(data, GROUPS)):
        c = pp.FOCAL if n == "Ours" else pp.NEUTRAL
        ax.scatter(i + rng.uniform(-0.12, 0.12, len(d)), d, s=12, color=c,
                   edgecolor="white", lw=0.3, zorder=3)
        ax.hlines(d.mean(), i - 0.25, i + 0.25, color=pp.TEXT, lw=1.2)
    ax.set_xticks(range(3), GROUPS)
    ax.set_xlim(-0.6, 2.6)
    ax.set_ylabel("Score")
    ax.set_title("line = mean, n = 8 per group", fontsize=plt.rcParams["legend.fontsize"])


@recipe("Swarm / beeswarm")
def beeswarm(fig):
    ax = fig.subplots()
    pp.beeswarm(ax, _three(), GROUPS, focal="Ours", size=3)
    ax.set_ylabel("Score")


@recipe("Raincloud")
def raincloud(fig):
    ax = fig.subplots()
    pp.raincloud(ax, _three(), GROUPS, focal="Ours")
    ax.set_ylabel("Score")


@recipe("Ridgeline (densities over layers)", aspect=1.0)
def ridgeline(fig):
    ax = fig.subplots()
    grid = np.linspace(-4, 9, 400)        # wide enough that no density is cut off
    rng = np.random.default_rng(3)
    layers = [0, 4, 8, 12, 16, 20, 24]
    colors = pp.sequential(len(layers), "Blues")
    step = 1.0
    for k, (L, c) in enumerate(zip(layers, colors)):
        x = rng.normal(0.18 * L - 1, 0.6 + 0.04 * L, 400)
        y = pp.kde(x, grid)
        y = 1.6 * y / y.max()
        base = -k * step
        y = np.where(y > 0.03, y, np.nan)    # no hairline along the empty tails
        ax.fill_between(grid, base, base + y, color=c, lw=0, zorder=2 * k)
        ax.plot(grid, base + y, color="white", lw=0.8, zorder=2 * k + 1)
    ax.set_yticks([-k * step for k in range(len(layers))], [f"L{L}" for L in layers])
    ax.set_ylim(-(len(layers) - 1) * step - 0.1, 1.8)
    ax.set_xlim(-3.5, 9.5)
    ax.set_xlabel("Activation value")
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)


@recipe("ECDF / CDF")
def ecdf(fig):
    ax = fig.subplots()
    rng = np.random.default_rng(4)
    lat = {"Base-A": rng.lognormal(4.6, 0.5, 500), "Ours": rng.lognormal(4.2, 0.35, 500)}
    for n, c in zip(lat, [pp.NEUTRAL, pp.FOCAL]):
        ax.ecdf(lat[n], color=c, label=n)
        p95 = np.percentile(lat[n], 95)
        ax.plot(p95, 0.95, "o", color=c, ms=3)
    ax.axhline(0.95, color=pp.GRID, lw=0.6, zorder=0)
    ax.set_xscale("log")
    ticks = [20, 50, 100, 200, 500]          # a log axis needs several labelled ticks
    ax.set_xticks(ticks, [str(t) for t in ticks])
    ax.xaxis.set_minor_formatter(plt.NullFormatter())
    ax.set_xlabel("Latency (ms, log scale)")
    ax.set_ylabel("Fraction of requests")
    ax.set_ylim(0, 1.01)
    ax.legend(loc="lower right")
    ax.annotate("dots = 95th percentile", (0.02, 0.95), xycoords=("axes fraction", "data"),
                xytext=(0, -3), textcoords="offset points", va="top",
                fontsize=plt.rcParams["legend.fontsize"], color=pp.NEUTRAL)


@recipe("Q-Q plot", aspect=0.9)
def qq_plot(fig):
    ax = fig.subplots()
    x = np.random.default_rng(5).standard_t(4, 300)           # heavy tails
    th, smp = pp.qq_points(x)
    lim = [min(th.min(), smp.min()) - 0.2, max(th.max(), smp.max()) + 0.2]
    ax.plot(lim, lim, color=pp.NEUTRAL, lw=0.8, ls="--", zorder=1)
    ax.scatter(th, smp, s=5, color=pp.FOCAL, lw=0)
    ax.set_xlabel("Normal quantiles")
    ax.set_ylabel("Sample quantiles (standardized)")
    ax.set_title("Residuals have heavy tails", fontsize=plt.rcParams["axes.titlesize"])


@recipe("Error bar plot (mean + 95 % CI)")
def errorbar_plot(fig):
    ax = fig.subplots()
    rng = np.random.default_rng(6)
    names = ["Base-A", "Base-B", "Base-C", "Ours"]
    seeds = [rng.normal(m, 1.5, 10) for m in (61, 63.5, 64, 68)]
    m = np.array([s.mean() for s in seeds])
    ci = np.array([pp.bootstrap_ci(s) for s in seeds])
    x = np.arange(len(names))
    c = [pp.FOCAL if n == "Ours" else pp.TEXT for n in names]
    for i in x:
        ax.errorbar(i, m[i], yerr=[[m[i] - ci[i, 0]], [ci[i, 1] - m[i]]], fmt="o",
                    color=c[i], ms=4, elinewidth=1, capsize=0)
    ax.set_xticks(x, names)
    ax.set_xlim(-0.5, len(names) - 0.5)
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("mean, 95 % bootstrap CI, 10 seeds", fontsize=plt.rcParams["legend.fontsize"])

"""4. Scale and log: scaling laws."""
import matplotlib.pyplot as plt
import numpy as np

import paperplots as pp
from _registry import recipe


def _plain_log_y(ax, ticks):
    """Log y with readable plain ticks (a narrow range has no decade ticks)."""
    digits = max(len(f"{t:g}".partition(".")[2]) for t in ticks)
    ax.set_yticks(ticks, [f"{t:.{digits}f}" for t in ticks])   # 1.0 not 1 next to 1.2
    ax.yaxis.set_minor_formatter(plt.NullFormatter())


def _runs():
    c = np.logspace(18, 22, 9)                           # compute (FLOPs)
    loss = 38 * c ** -0.076 * np.exp(np.random.default_rng(0).normal(0, 0.01, len(c)))
    return c, loss


@recipe("Log-log plot", aspect=0.85)
def loglog(fig):
    ax = fig.subplots()
    c, loss = _runs()
    ax.loglog(c, loss, "o", color=pp.FOCAL, ms=4)
    ax.set_xlabel("Compute (FLOPs)")
    ax.set_ylabel("Validation loss")
    _plain_log_y(ax, [0.8, 1.0, 1.2, 1.4, 1.6])


@recipe("Semi-log plot")
def semilog(fig):
    ax = fig.subplots()
    tokens = np.logspace(8, 12, 30)
    acc = 25 + 50 / (1 + (2e10 / tokens) ** 0.8)
    ax.semilogx(tokens, acc, color=pp.FOCAL)
    ax.axhline(25, color=pp.NEUTRAL, lw=0.8, ls=":")
    ax.text(1e12, 26, "chance", va="bottom", ha="right", color=pp.NEUTRAL,
            fontsize=plt.rcParams["legend.fontsize"])
    ax.set_xlabel("Training tokens (log)")
    ax.set_ylabel("Accuracy (%)")


@recipe("Power-law fit (equation on plot)", aspect=0.85)
def power_law(fig):
    ax = fig.subplots()
    c, loss = _runs()
    a, b = pp.power_law_fit(c, loss)
    xx = np.logspace(17.8, 22.2, 50)
    ax.loglog(xx, a * xx ** b, ls="--", color=pp.NEUTRAL, lw=1)
    ax.loglog(c, loss, "o", color=pp.FOCAL, ms=4)
    ax.text(0.95, 0.92, rf"$L = {a:.1f}\,C^{{{b:.3f}}}$", transform=ax.transAxes,
            ha="right", va="top")
    ax.set_xlabel("Compute (FLOPs)")
    ax.set_ylabel("Validation loss")
    _plain_log_y(ax, [0.8, 1.0, 1.2, 1.4, 1.6])


@recipe("IsoFLOP curves", aspect=0.85)
def isoflop(fig):
    ax = fig.subplots()
    budgets = [1e19, 1e20, 1e21, 1e22]
    colors = pp.sequential(len(budgets), "Blues")
    best = []
    for C, col in zip(budgets, colors):
        n_opt = 0.1 * C ** 0.5
        n = n_opt * np.logspace(-0.8, 0.8, 9)
        loss = 1.7 + 410 / C ** 0.155 * (1 + 0.12 * np.log10(n / n_opt) ** 2)
        ax.plot(n, loss, "o-", color=col, ms=2.5, lw=1, label=rf"$10^{{{np.log10(C):.0f}}}$")
        best.append((n[np.argmin(loss)], loss.min()))
    bx, by = zip(*best)
    ax.plot(bx, by, color=pp.TEXT, lw=0.8, ls="--", zorder=0)
    ax.set_xscale("log")
    ax.set_xlabel("Parameters")
    ax.set_ylabel("Final loss")
    pp.k_axis(ax, "x")
    ax.legend(title="FLOPs", loc="upper right", handlelength=1)


@recipe("Extrapolation (fit small, predict big)", aspect=0.85)
def extrapolation(fig):
    ax = fig.subplots()
    n = np.logspace(7, 9.5, 6)
    loss = 2.0 + 400 * n ** -0.34
    a_fit = np.polyfit(np.log(n), np.log(loss - 2.0), 1)
    xx = np.logspace(7, 11.3, 60)
    pred = 2.0 + np.exp(np.polyval(a_fit, np.log(xx)))
    seen = xx <= n.max()
    ax.plot(xx[seen], pred[seen], color=pp.NEUTRAL, lw=1)
    ax.plot(xx[~seen], pred[~seen], color=pp.NEUTRAL, lw=1, ls="--")
    ax.plot(n, loss, "o", color=pp.TEXT, ms=3.5, label="fit runs")
    big = 1e11
    ax.plot(big, 2.0 + 400 * big ** -0.34 + 0.01, "*", color=pp.FOCAL, ms=8, label="100B run")
    ax.axvspan(n.max(), xx.max(), color="#F3F3F3", lw=0, zorder=0)
    ax.text(0.97, 0.92, "extrapolated", transform=ax.transAxes, ha="right",
            color=pp.NEUTRAL, fontsize=plt.rcParams["legend.fontsize"])
    ax.set_xscale("log")
    ax.set_xlim(xx.min() / 1.25, xx.max())        # first run not on the spine
    pp.k_axis(ax, "x")
    ax.set_xlabel("Parameters")
    ax.set_ylabel("Loss")
    ax.legend(loc="lower left")

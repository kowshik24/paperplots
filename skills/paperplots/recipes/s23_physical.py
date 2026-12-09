"""23. Physics, earth and space: Hertzsprung–Russell diagram, Taylor diagram."""
import matplotlib.pyplot as plt
import numpy as np

import paperplots as pp
from _registry import recipe

FS = lambda: plt.rcParams["legend.fontsize"]  # noqa: E731


@recipe("Hertzsprung–Russell diagram", aspect=1.0)
def hr_diagram(fig):
    ax = fig.subplots()
    rng = np.random.default_rng(0)
    logT_ms = rng.uniform(3.48, 4.4, 900)                         # main sequence
    logL_ms = 6.3 * (logT_ms - np.log10(5772)) + rng.normal(0, 0.25, logT_ms.size)
    logT_g = rng.uniform(3.55, 3.72, 160)                         # giant branch
    logL_g = 1.0 + 9 * (3.72 - logT_g) + rng.normal(0, 0.3, logT_g.size)
    logT_wd = rng.uniform(3.85, 4.4, 60)                          # white dwarfs
    logL_wd = -3.2 + 3.6 * (logT_wd - 3.85) + rng.normal(0, 0.2, logT_wd.size)
    T = 10 ** np.r_[logT_ms, logT_g, logT_wd]
    L = 10 ** np.r_[logL_ms, logL_g, logL_wd]
    ax.scatter(T, L, c=np.log10(T), cmap="RdYlBu", vmin=3.5, vmax=4.3, s=3, lw=0, rasterized=True)
    ax.plot(5772, 1, "o", ms=5, mfc="none", mec=pp.TEXT, mew=1)
    ax.annotate("Sun", (5772, 1), xytext=(9000, 0.05), fontsize=FS(), ha="center",
                arrowprops=dict(arrowstyle="-", color=pp.TEXT, lw=0.6))
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(30000, 2800)                                      # hot stars on the left
    ax.set_ylim(1e-4, 1e5)
    ax.set_xticks([30000, 10000, 5000, 3000], ["30 000", "10 000", "5000", "3000"])
    ax.xaxis.set_minor_formatter(plt.NullFormatter())
    ax.set_yticks([1e-4, 1e-2, 1, 1e2, 1e4], ["$10^{-4}$", "$10^{-2}$", "1", "$10^{2}$", "$10^{4}$"])
    ax.set_xlabel("Surface temperature (K)")
    ax.set_ylabel(r"Luminosity ($L_\odot$)")
    fs = FS()
    ax.annotate("main sequence", (14000, 250), xytext=(22000, 3), fontsize=fs, color=pp.NEUTRAL,
                ha="center", arrowprops=dict(arrowstyle="-", color=pp.NEUTRAL, lw=0.6))
    ax.text(5200, 3e3, "giants", fontsize=fs, color=pp.NEUTRAL)
    ax.text(20000, 2e-4, "white dwarfs", fontsize=fs, color=pp.NEUTRAL, ha="center")


@recipe("Taylor diagram (model skill)", aspect=1.25)
def taylor_diagram(fig):
    ax = fig.add_subplot(projection="polar")
    ax.set_thetamin(0)
    ax.set_thetamax(90)
    smax = 1.6
    r = np.linspace(0, smax, 80)
    th = np.linspace(0, np.pi / 2, 80)
    R, TH = np.meshgrid(r, th)
    rms = np.sqrt(R ** 2 + 1 - 2 * R * np.cos(TH))                # centred RMS difference
    cs = ax.contour(TH, R, rms, levels=[0.25, 0.5, 0.75, 1.0], colors=pp.NEUTRAL, linewidths=0.6,
                    linestyles=":")
    ax.clabel(cs, fmt="%.2g", fontsize=FS() - 1, inline_spacing=2)
    ax.plot(np.linspace(0, np.pi / 2, 100), np.ones(100), color=pp.TEXT, lw=0.6, ls="--")
    corr_ticks = [0, 0.2, 0.4, 0.6, 0.8, 0.9, 0.95, 0.99]
    ax.set_thetagrids(np.degrees(np.arccos(corr_ticks)), [f"{c:g}" for c in corr_ticks])
    ax.set_rlim(0, smax)
    ax.set_rticks([0.5, 1.0, 1.5])
    ax.plot(0, 1, "*", ms=9, color=pp.TEXT, clip_on=False, zorder=5)
    models = {"Ours": (0.95, 1.05), "Model-A": (0.88, 0.80), "Model-B": (0.80, 1.30),
              "Model-C": (0.65, 0.95)}
    for (name, (c, s)), col, mk in zip(models.items(), [pp.FOCAL, "#E69F00", "#009E73", "#CC79A7"],
                                       "osD^"):
        ax.plot(np.arccos(c), s, mk, ms=5, color=col, zorder=4, ls="", label=name)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncols=4, handletextpad=0.2,
              columnspacing=0.8)
    ax.text(np.radians(45), smax * 1.24, "Correlation", rotation=-45, ha="center", va="center")
    ax.set_xlabel("Normalised standard deviation", labelpad=16)
    ax.grid(color=pp.GRID, lw=0.5)
    ax.set_title("star = observations; dotted = centred RMS error", fontsize=FS(), loc="left")

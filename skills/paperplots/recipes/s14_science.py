"""14. Field-specific plots: medicine, genomics, physics, audio, geo."""
import matplotlib.pyplot as plt
import numpy as np

import paperplots as pp
from _registry import recipe


@recipe("Forest plot (effect sizes + CI)", aspect=0.85)
def forest(fig):
    ax = fig.subplots()
    studies = ["Smith 2019", "Lee 2020", "Garcia 2021", "Chen 2022", "Okafor 2023"]
    est = np.array([0.82, 0.71, 0.95, 0.66, 0.78])
    lo = np.array([0.61, 0.52, 0.70, 0.45, 0.62])
    hi = np.array([1.10, 0.97, 1.29, 0.97, 0.98])
    w = 1 / ((np.log(hi) - np.log(lo)) / 3.92) ** 2         # inverse-variance weights
    pooled = np.exp(np.sum(w * np.log(est)) / w.sum())
    se = 1 / np.sqrt(w.sum())
    plo, phi = pooled * np.exp(-1.96 * se), pooled * np.exp(1.96 * se)
    y = np.arange(len(studies), 0, -1)
    ax.hlines(y, lo, hi, color=pp.TEXT, lw=0.8)
    ax.scatter(est, y, s=12 + 60 * w / w.max(), marker="s", color=pp.TEXT, zorder=3)
    ax.fill([plo, pooled, phi, pooled], [0, 0.22, 0, -0.22], color=pp.FOCAL)
    ax.axvline(1, color=pp.NEUTRAL, lw=0.7, ls="--")
    ax.set_xscale("log")
    ax.set_xticks([0.5, 0.75, 1, 1.5], ["0.5", "0.75", "1", "1.5"])
    ax.xaxis.set_minor_formatter(plt.NullFormatter())
    ax.set_yticks(list(y) + [0], studies + ["Pooled"])
    ax.get_yticklabels()[-1].set_color(pp.FOCAL)
    ax.set_ylim(-0.7, len(studies) + 0.6)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Hazard ratio (95 % CI, log); < 1 favours treatment")
    # the numbers, right of the plot, as every forest plot in a journal prints them
    fs = plt.rcParams["legend.fontsize"]
    tr = ax.get_yaxis_transform()                # x in axes fraction, y in data
    ax.text(1.03, len(studies) + 0.45, "HR [95 % CI]", transform=tr, fontsize=fs,
            va="center", weight="bold")
    for yi, e, l, h in zip(list(y) + [0], list(est) + [pooled], list(lo) + [plo], list(hi) + [phi]):
        ax.text(1.03, yi, f"{e:.2f} [{l:.2f}, {h:.2f}]", transform=tr, va="center", fontsize=fs,
                color=pp.FOCAL if yi == 0 else pp.TEXT)


@recipe("Kaplan-Meier survival curve")
def kaplan_meier(fig):
    ax = fig.subplots()
    rng = np.random.default_rng(0)
    arms = {"Control": rng.exponential(14, 80), "Treatment": rng.exponential(24, 80)}
    for (name, t), c in zip(arms.items(), [pp.NEUTRAL, pp.FOCAL]):
        cens = rng.uniform(5, 40, len(t))
        obs, ev = np.minimum(t, cens), t <= cens
        tt, s, lo, hi = pp.kaplan_meier(obs, ev)
        # carry the last value to the end of follow-up (censored tail)
        tt, s, lo, hi = np.r_[tt, obs.max()], np.r_[s, s[-1]], np.r_[lo, lo[-1]], np.r_[hi, hi[-1]]
        ax.step(tt, s, where="post", color=c, label=f"{name} (n = {len(t)})")
        ax.fill_between(tt, lo, hi, step="post", color=c, alpha=0.15, lw=0)
        cen = obs[~ev]
        ax.plot(cen, s[np.searchsorted(tt, cen, "right") - 1], "|", color=c, ms=3,
                mew=0.6)                                     # censoring ticks
    ax.set_ylim(0, 1.02)
    ax.set_xlim(0, 40)
    ax.set_xlabel("Months")
    ax.set_ylabel("Survival probability")
    ax.legend(loc="upper right")


def _de_genes(seed=1, n=3000):
    rng = np.random.default_rng(seed)
    lfc = rng.normal(0, 0.8, n)
    lfc[:120] += rng.choice([-1, 1], 120) * rng.uniform(1.5, 4, 120)
    p = 10 ** -(np.abs(lfc) ** 1.6 * rng.uniform(0.3, 1.6, n))
    mean = 10 ** rng.uniform(0.5, 4.5, n)
    return lfc, np.clip(p, 1e-30, 1), mean


@recipe("Volcano plot", aspect=0.85)
def volcano(fig):
    ax = fig.subplots()
    lfc, p, _ = _de_genes()
    nl = -np.log10(p)
    up = (lfc > 1) & (p < 0.01)
    down = (lfc < -1) & (p < 0.01)
    ax.scatter(lfc[~(up | down)], nl[~(up | down)], s=2, color="#CCCCCC", lw=0, rasterized=True)
    ax.scatter(lfc[up], nl[up], s=4, color="#B2182B", lw=0, label=f"up ({up.sum()})")
    ax.scatter(lfc[down], nl[down], s=4, color="#2166AC", lw=0, label=f"down ({down.sum()})")
    for x in (-1, 1):
        ax.axvline(x, color=pp.NEUTRAL, lw=0.5, ls="--")
    ax.axhline(2, color=pp.NEUTRAL, lw=0.5, ls="--")
    for side in (lfc > 0, lfc < 0):                    # label the top hit per side
        i = np.flatnonzero(side)[np.argmin(p[side])]
        ax.annotate(f"GENE{i}", (lfc[i], nl[i]), xytext=(-4 if lfc[i] > 0 else 4, 0),
                    textcoords="offset points", ha="right" if lfc[i] > 0 else "left",
                    va="center", fontsize=plt.rcParams["xtick.labelsize"])
    ax.set_xlabel(r"$\log_2$ fold change")
    ax.set_ylabel(r"$-\log_{10}\,p$")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1), ncols=2, handletextpad=0.1, markerscale=2)


@recipe("Manhattan plot", width="full", aspect=0.32)
def manhattan(fig):
    ax = fig.subplots()
    rng = np.random.default_rng(2)
    sizes = np.linspace(250, 60, 22).astype(int)
    x0, ticks = 0, []
    for c, n in enumerate(sizes):
        pos = np.sort(rng.uniform(0, n, n * 8))
        nl = -np.log10(rng.uniform(0, 1, len(pos)))
        if c in (5, 15):                                      # two hits
            k = rng.integers(0, len(pos))
            nl[k - 10:k + 10] += np.exp(-np.linspace(-2, 2, 20) ** 2) * 9
        ax.scatter(x0 + pos, nl, s=1.5, lw=0, rasterized=True,
                   color=["#4E62D9", "#9AA6EC"][c % 2])
        ticks.append(x0 + n / 2)
        x0 += n + 10
    ax.axhline(-np.log10(5e-8), color="#A33A3A", lw=0.7, ls="--")
    ax.text(x0, -np.log10(5e-8) + 0.3, r"$p = 5\times10^{-8}$", ha="right", va="bottom",
            color="#A33A3A", fontsize=plt.rcParams["xtick.labelsize"])
    ax.set_xticks(ticks, [str(i + 1) if i < 12 or i % 2 == 1 else "" for i in range(22)])
    ax.set_xlim(-5, x0)
    ax.set_ylim(0, None)
    ax.tick_params(axis="x", length=0)
    ax.set_xlabel("Chromosome")
    ax.set_ylabel(r"$-\log_{10}\,p$")


@recipe("MA plot", aspect=0.75)
def ma_plot(fig):
    ax = fig.subplots()
    lfc, p, mean = _de_genes(3)
    sig = p < 0.01
    ax.scatter(mean[~sig], lfc[~sig], s=2, color="#CCCCCC", lw=0, rasterized=True)
    ax.scatter(mean[sig], lfc[sig], s=3, color=pp.FOCAL, lw=0, label="p < 0.01")
    ax.axhline(0, color=pp.TEXT, lw=0.7)
    ax.set_xscale("log")
    ax.set_xlabel("Mean expression (log)")
    ax.set_ylabel(r"$\log_2$ fold change")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1), markerscale=2)


@recipe("Phase diagram (regimes vs two knobs)", aspect=0.85)
def phase_diagram(fig):
    ax = fig.subplots()
    wd, frac = np.meshgrid(np.logspace(-4, 0, 200), np.linspace(0.1, 0.9, 200))
    regime = np.where(frac < 0.25, 0, np.where(np.log10(wd) > -1.2 - 2 * (frac - 0.25), 2, 1))
    regime[(np.log10(wd) > -0.4)] = 3
    cols = ["#E8E8E8", "#C9CFF3", pp.FOCAL, "#F2C9B6"]
    names = ["Memorization", "Slow grokking", "Grokking", "Confusion"]
    ax.contourf(wd, frac, regime, levels=[-0.5, 0.5, 1.5, 2.5, 3.5],
                colors=cols)
    ax.contour(wd, frac, regime, levels=[0.5, 1.5, 2.5], colors="white", linewidths=1)
    for (x, y), n, c in zip([(3e-3, 0.17), (1.1e-3, 0.6), (1e-1, 0.62), (0.65, 0.5)], names, cols):
        ax.text(x, y, n, ha="center", va="center", color=pp._ink(c),
                fontsize=plt.rcParams["legend.fontsize"], rotation=90 if n == "Confusion" else 0)
    ax.set_xscale("log")
    ax.set_xlabel("Weight decay (log)")
    ax.set_ylabel("Training fraction")


@recipe("Spectrogram (frequency vs time)", width="full", aspect=0.32)
def spectrogram(fig):
    ax = fig.subplots()
    sr = 8000
    t = np.arange(0, 2.0, 1 / sr)
    f = 300 + 1200 * t ** 2
    x = np.sin(2 * np.pi * np.cumsum(f) / sr) + 0.4 * np.sin(2 * np.pi * 2 * np.cumsum(f) / sr)
    x += np.random.default_rng(4).normal(0, 0.1, len(t))
    Pxx, freqs, bins, im = ax.specgram(x, NFFT=256, Fs=sr, noverlap=192, cmap="magma",
                                       vmin=-80, rasterized=True)
    ax.set_ylim(0, 4000)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Frequency (Hz)")
    cb = fig.colorbar(im, ax=ax, pad=0.01, fraction=0.03)
    cb.set_label("Power (dB)")
    cb.outline.set_visible(False)


@recipe("Polar plot (angle data)", aspect=1.1)
def polar(fig):
    ax = fig.add_subplot(projection="polar")
    rng = np.random.default_rng(5)
    ang = np.concatenate([rng.vonmises(np.pi / 3, 4, 300), rng.vonmises(-2.2, 6, 150)])
    counts, edges = np.histogram(ang, bins=24, range=(-np.pi, np.pi))
    ax.bar(edges[:-1], counts, width=np.diff(edges), align="edge", color=pp.FOCAL,
           edgecolor="white", lw=0.5)
    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)
    ax.set_yticks([20, 40], ["20", "40"], color=pp.NEUTRAL)
    ax.set_rlabel_position(100)
    ax.grid(color=pp.GRID, lw=0.6)
    ax.spines["polar"].set_visible(False)
    ax.set_title("Wind direction (count per 15°)", loc="center", pad=12)


@recipe("Ternary plot (three parts summing to 1)", aspect=0.92)
def ternary(fig):
    ax = fig.subplots()
    h = np.sqrt(3) / 2
    to_xy = lambda a, b, c: (b + c / 2, c * h)               # a + b + c = 1
    ax.plot([0, 1, 0.5, 0], [0, 0, h, 0], color=pp.TEXT, lw=0.8)
    for v in (0.2, 0.4, 0.6, 0.8):                          # grid
        for p, q in [((v, 0, 1 - v), (v, 1 - v, 0)), ((0, v, 1 - v), (1 - v, v, 0)),
                     ((0, 1 - v, v), (1 - v, 0, v))]:
            ax.plot(*zip(to_xy(*p), to_xy(*q)), color=pp.GRID, lw=0.5, zorder=0)
    rng = np.random.default_rng(6)
    mix = rng.dirichlet([4, 2, 2], 60)
    score = 70 + 20 * mix[:, 1] - 15 * (mix[:, 0] - 0.5) ** 2 + rng.normal(0, 1.5, 60)
    x, y = to_xy(mix[:, 0], mix[:, 1], mix[:, 2])
    sc = ax.scatter(x, y, c=score, cmap="viridis", s=12, lw=0, zorder=3)
    fs = plt.rcParams["legend.fontsize"]
    # tick labels on each edge: the fraction of the corner the edge runs towards
    for v in (0.2, 0.4, 0.6, 0.8):
        lab = f"{v:.1f}"
        ax.text(*to_xy(1 - v, v, 0), lab, ha="center", va="top", fontsize=6,
                color=pp.NEUTRAL, transform=ax.transData).set_y(-0.025)     # Code
        bx, by = to_xy(0, 1 - v, v)
        ax.text(bx + 0.025, by, lab, ha="left", va="center", fontsize=6, color=pp.NEUTRAL)   # Math
        lx, ly = to_xy(v, 0, 1 - v)
        ax.text(lx - 0.025, ly, lab, ha="right", va="center", fontsize=6, color=pp.NEUTRAL)  # Web
    ax.text(-0.03, -0.04, "Web", ha="right", va="top", fontsize=fs)
    ax.text(1.03, -0.04, "Code", ha="left", va="top", fontsize=fs)
    ax.text(0.5, h + 0.04, "Math", ha="center", va="bottom", fontsize=fs)
    ax.set_aspect("equal")
    ax.axis("off")
    cb = fig.colorbar(sc, ax=ax, fraction=0.04, pad=0.0)
    cb.set_label("Avg. score")
    cb.outline.set_visible(False)


@recipe("Contour / isolines", aspect=0.85)
def contour(fig):
    ax = fig.subplots()
    x, y = np.meshgrid(np.linspace(-2, 2, 200), np.linspace(-1, 3, 200))
    z = (1 - x) ** 2 + 5 * (y - x ** 2) ** 2                 # Rosenbrock
    levels = np.logspace(-1, 2.5, 10)
    cs = ax.contour(x, y, z, levels=levels, cmap="Blues_r", linewidths=0.8)
    ax.clabel(cs, levels[::2], fmt=lambda v: f"{v:.2g}", fontsize=plt.rcParams["xtick.labelsize"])
    ax.plot(1, 1, "*", color=pp.FOCAL, ms=8)
    ax.set_xlabel(r"$\theta_1$")
    ax.set_ylabel(r"$\theta_2$")


@recipe("Vector field / quiver", aspect=0.9)
def quiver(fig):
    ax = fig.subplots()
    x, y = np.meshgrid(np.linspace(-2, 2, 14), np.linspace(-2, 2, 14))   # no point at 0
    u, v = -y - 0.3 * x, x - 0.3 * y                        # damped rotation
    speed = np.hypot(u, v)
    q = ax.quiver(x, y, u / speed, v / speed, speed, cmap="Blues", scale=22, width=0.006)
    ax.set_aspect("equal")
    ax.set_xlabel("$x$")
    ax.set_ylabel("$y$")
    cb = fig.colorbar(q, ax=ax, fraction=0.04, pad=0.02)
    cb.set_label("Speed")
    cb.outline.set_visible(False)


# Tile-grid map: one equal square per US state (row, column). Equal tiles stop
# large, sparse states from dominating; real boundaries need geopandas
# (gdf.plot(column=..., cmap=..., scheme="quantiles", k=5)) with the same
# classes and colours.
STATE_TILES = {
    "AK": (0, 0), "ME": (0, 11), "WI": (1, 6), "VT": (1, 10), "NH": (1, 11),
    "WA": (2, 1), "ID": (2, 2), "MT": (2, 3), "ND": (2, 4), "MN": (2, 5), "IL": (2, 6),
    "MI": (2, 7), "NY": (2, 9), "MA": (2, 10),
    "OR": (3, 1), "NV": (3, 2), "WY": (3, 3), "SD": (3, 4), "IA": (3, 5), "IN": (3, 6),
    "OH": (3, 7), "PA": (3, 8), "NJ": (3, 9), "CT": (3, 10), "RI": (3, 11),
    "CA": (4, 1), "UT": (4, 2), "CO": (4, 3), "NE": (4, 4), "MO": (4, 5), "KY": (4, 6),
    "WV": (4, 7), "VA": (4, 8), "MD": (4, 9), "DE": (4, 10),
    "AZ": (5, 2), "NM": (5, 3), "KS": (5, 4), "AR": (5, 5), "TN": (5, 6), "NC": (5, 7),
    "SC": (5, 8), "DC": (5, 9),
    "OK": (6, 4), "LA": (6, 5), "MS": (6, 6), "AL": (6, 7), "GA": (6, 8),
    "HI": (7, 0), "TX": (7, 4), "FL": (7, 9),
}


@recipe("Choropleth (tile-grid map)", aspect=0.78)
def choropleth(fig):
    import matplotlib.colors as mcolors
    ax = fig.subplots()
    rng = np.random.default_rng(4)
    vals = {st: float(np.clip(28 + 4 * c - 1.5 * r + rng.normal(0, 4), 10, 70))
            for st, (r, c) in STATE_TILES.items()}
    edges = np.quantile(list(vals.values()), np.linspace(0, 1, 6))   # 5 quantile classes
    cmap = plt.get_cmap("Blues")
    colors = [cmap(x) for x in np.linspace(0.18, 0.9, 5)]
    for st, (r, c) in STATE_TILES.items():
        k = min(np.searchsorted(edges, vals[st], side="right") - 1, 4)
        ax.add_patch(plt.Rectangle((c, -r), 0.92, 0.92, color=colors[k], lw=0))
        dark = sum(mcolors.to_rgb(colors[k])) < 1.6
        ax.text(c + 0.46, -r + 0.46, st, ha="center", va="center", fontsize=6,
                color="white" if dark else pp.TEXT)
    ax.set_xlim(-0.2, 12.1)
    ax.set_ylim(-7.3, 1.25)
    ax.set_aspect("equal")
    ax.axis("off")
    # Legend as a classed strip with the class edges, top left (empty sea).
    for k, col in enumerate(colors):
        ax.add_patch(plt.Rectangle((1.6 + k * 0.85, 0.15), 0.85, 0.3, color=col, lw=0))
    for k, e in enumerate(edges):
        ax.text(1.6 + k * 0.85, 0.05, f"{e:.0f}", ha="center", va="top", fontsize=6, color=pp.TEXT)
    ax.text(1.6, 0.6, "Adults using an AI assistant weekly (%), quintiles", fontsize=6,
            color=pp.TEXT, va="bottom")


@recipe("Ratio panel (HEP style: data / prediction)", aspect=1.0)
def ratio_panel(fig):
    ax, axr = pp.ratio_axes(fig, ratio=3)
    rng = np.random.default_rng(7)
    edges = np.linspace(100, 180, 33)
    c = (edges[:-1] + edges[1:]) / 2
    w = np.diff(edges)
    bkg = 900 * np.exp(-(c - 100) / 30)
    sig = 120 * np.exp(-0.5 * ((c - 125) / 2.5) ** 2)
    data = rng.poisson(bkg + sig)
    ax.bar(c, bkg, width=w, color="#C9CFF3", label="Background", lw=0)
    ax.bar(c, sig, width=w, bottom=bkg, color=pp.FOCAL, label="Signal", lw=0)
    ax.errorbar(c, data, yerr=np.sqrt(data), xerr=w / 2, fmt="o", ms=2.5, color="black",
                elinewidth=0.7, capsize=0, label="Data")
    ax.set_ylabel(f"Events / {w[0]:.1f} GeV")
    ax.legend(loc="upper right")
    pred = bkg + sig
    axr.errorbar(c, data / pred, yerr=np.sqrt(data) / pred, xerr=w / 2, fmt="o", ms=2.5,
                 color="black", elinewidth=0.7, capsize=0)
    axr.fill_between(edges, np.r_[1 - 1 / np.sqrt(pred), 1 - 1 / np.sqrt(pred[-1])],
                     np.r_[1 + 1 / np.sqrt(pred), 1 + 1 / np.sqrt(pred[-1])],
                     step="post", color="#DDDDDD", lw=0)
    axr.axhline(1, color=pp.TEXT, lw=0.7)
    axr.set_ylim(0.75, 1.25)
    axr.set_yticks([0.8, 1.0, 1.2])
    axr.set_ylabel("Data / pred.")
    axr.set_xlabel(r"$m_{\gamma\gamma}$ (GeV)")
    axr.set_xlim(edges[0], edges[-1])

"""19. Many dimensions: scree, biplot, loadings, corner plot."""
import matplotlib.pyplot as plt
import numpy as np

import paperplots as pp
from _registry import recipe

FEATURES = ["Length", "Perplexity", "Toxicity", "Readability", "Repetition", "Diversity"]


def _pca_data(seed=0):
    rng = np.random.default_rng(seed)
    z = rng.normal(size=(300, 2))
    W = np.array([[0.9, 0.1], [0.8, -0.3], [0.1, 0.9], [-0.7, 0.2], [0.6, 0.6], [-0.5, 0.5]])
    X = z @ W.T + rng.normal(0, 0.35, (300, 6))
    X = (X - X.mean(0)) / X.std(0)
    U, S, Vt = np.linalg.svd(X, full_matrices=False)
    return X, U * S, Vt, S ** 2 / np.sum(S ** 2), (z[:, 0] > 0).astype(int)


@recipe("Scree plot (variance per component)")
def scree(fig):
    ax = fig.subplots()
    *_, var, _ = _pca_data()
    k = np.arange(1, len(var) + 1)
    ax.bar(k, 100 * var, color=[pp.FOCAL] * 2 + ["#B9B9B9"] * (len(k) - 2), width=0.65)
    ax.plot(k, 100 * np.cumsum(var), color=pp.TEXT, marker="o", ms=3, lw=1)
    ax.set_xticks(k, [f"PC{i}" for i in k])
    ax.set_ylim(0, 102)
    ax.set_ylabel("Variance explained (%)")
    ax.set_title(f"bars = per component, line = cumulative; 2 PCs keep {100 * var[:2].sum():.0f} %",
                 fontsize=plt.rcParams["legend.fontsize"], loc="left")


@recipe("Biplot (PCA scores + loading arrows)", aspect=1.1)
def biplot(fig):
    ax = fig.subplots()
    X, T, Vt, var, cls = _pca_data()
    s = 0.6 * T[:, :2] / np.abs(T[:, :2]).max(0)      # scores inside the arrow tips
    for c, col, name in ((0, "#B9B9B9", "human"), (1, pp.FOCAL, "model")):
        m = cls == c
        ax.scatter(s[m, 0], s[m, 1], s=6, color=col, lw=0, alpha=0.7, label=name)
    fs = plt.rcParams["legend.fontsize"]
    for j, f in enumerate(FEATURES):
        r = np.hypot(Vt[0, j], Vt[1, j])
        vx, vy = Vt[0, j] / r * 0.75, Vt[1, j] / r * 0.75    # unit directions, scaled to fit
        ax.annotate("", (vx, vy), (0, 0), arrowprops=dict(arrowstyle="-|>", color=pp.TEXT, lw=0.8))
        ax.text(vx * 1.1, vy * 1.1, f, fontsize=fs, color=pp.TEXT,       # just past the tip
                ha="left" if vx > 0.2 else "right" if vx < -0.2 else "center",
                va="bottom" if vy > 0.2 else "top" if vy < -0.2 else "center")
    ax.set_xlabel(f"PC1 ({100 * var[0]:.0f} % var.)")
    ax.set_ylabel(f"PC2 ({100 * var[1]:.0f} % var.)")
    ax.set_xlim(-1.25, 1.25)
    ax.set_ylim(-1.25, 1.25)
    ax.set_aspect("equal")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1), ncols=2, markerscale=2)


@recipe("Loadings plot (feature weights per component)", aspect=0.85)
def loadings(fig):
    ax = fig.subplots()
    *_, Vt, var, _ = _pca_data()
    L = Vt[:3].T
    im, cb = pp.annotated_heatmap(ax, L, FEATURES, [f"PC{i + 1}" for i in range(3)],
                                  cmap="RdBu_r", center=0, fmt="{:.2f}")
    cb.set_label("Loading")


@recipe("Corner plot (posterior pairs + marginals)", aspect=1.0)
def corner(fig):
    rng = np.random.default_rng(3)
    names = [r"$\alpha$", r"$\beta$", r"$E$"]
    sd = np.array([0.04, 0.09, 0.01])
    C = np.array([[1, 0.6, -0.3], [0.6, 1, -0.5], [-0.3, -0.5, 1]]) * np.outer(sd, sd)
    S = rng.multivariate_normal([0.34, 0.28, 1.69], C, 4000)
    k = len(names)
    axes = fig.subplots(k, k, gridspec_kw=dict(hspace=0.08, wspace=0.08))
    for i in range(k):
        for j in range(k):
            ax = axes[i, j]
            if j > i:
                ax.axis("off")
                continue
            if i == j:
                q = np.percentile(S[:, i], [16, 50, 84])
                ax.hist(S[:, i], bins=40, color=pp.FOCAL, histtype="step", lw=1)
                for v in q:
                    ax.axvline(v, color=pp.TEXT, lw=0.7, ls="--" if v != q[1] else "-")
                ax.set_yticks([])
                ax.set_title(f"{names[i]} = {q[1]:.2f}$^{{+{q[2] - q[1]:.2f}}}_{{-{q[1] - q[0]:.2f}}}$",
                             fontsize=plt.rcParams["legend.fontsize"])
                ax.spines["left"].set_visible(False)
            else:
                H, xe, ye = np.histogram2d(S[:, j], S[:, i], bins=30)
                Hs = np.sort(H.ravel())[::-1]
                cdf = np.cumsum(Hs) / Hs.sum()
                levels = sorted({Hs[np.searchsorted(cdf, p)] for p in (0.865, 0.393)})
                ax.contour((xe[:-1] + xe[1:]) / 2, (ye[:-1] + ye[1:]) / 2, H.T,
                           levels=levels, colors=[pp.lighten(pp.FOCAL, 0.4), pp.FOCAL],
                           linewidths=0.9)
                ax.scatter(S[::8, j], S[::8, i], s=0.6, color=pp.NEUTRAL, lw=0, rasterized=True)
            if i < k - 1:
                ax.set_xticklabels([])
            else:
                ax.set_xlabel(names[j])
            if j > 0 and i != j:
                ax.set_yticklabels([])
            elif i != j:
                ax.set_ylabel(names[i])
            ax.tick_params(labelsize=plt.rcParams["legend.fontsize"])
    for j in range(k):                                   # shared x per column
        lim = axes[k - 1, j].get_xlim()
        for i in range(j, k):
            axes[i, j].set_xlim(lim)

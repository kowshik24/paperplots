"""7. Embeddings and high dimensions."""
import matplotlib.pyplot as plt
import numpy as np

import paperplots as pp
from _registry import recipe

CLASSES = ["Sports", "Science", "Politics", "Arts"]
CLASS_COLORS = pp.OKABE_ITO[:4]


def _clusters(seed=0, spread=1.0):
    rng = np.random.default_rng(seed)
    centres = np.array([[-4, 2], [3, 3.5], [3, -3], [-3, -3.5]])
    pts = [c + rng.normal(0, spread, (120, 2)) for c in centres]
    return pts


def _embedding_plot(ax, pts, method):
    for p, n, c in zip(pts, CLASSES, CLASS_COLORS):
        ax.scatter(p[:, 0], p[:, 1], s=3, color=c, lw=0, alpha=0.8, rasterized=True)
        cx, cy = np.median(p, axis=0)
        ax.text(cx, p[:, 1].max() + 0.4, n, ha="center", va="bottom", color=c,
                fontsize=plt.rcParams["legend.fontsize"], fontweight="bold")
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_xlabel(f"{method} 1"); ax.set_ylabel(f"{method} 2")
    ax.set_aspect("equal", adjustable="datalim")


@recipe("t-SNE plot (clusters labelled in place)", aspect=0.9)
def tsne(fig):
    # coordinates from sklearn.manifold.TSNE(perplexity=30).fit_transform(X)
    _embedding_plot(fig.subplots(), _clusters(0, 0.9), "t-SNE")


@recipe("UMAP plot", aspect=0.9)
def umap(fig):
    # coordinates from umap.UMAP(n_neighbors=15, min_dist=0.1).fit_transform(X)
    _embedding_plot(fig.subplots(), _clusters(1, 0.6), "UMAP")


@recipe("PCA plot (variance on axes)", aspect=0.9)
def pca(fig):
    ax = fig.subplots()
    rng = np.random.default_rng(2)
    X = np.concatenate([rng.normal(m, 1, (100, 10)) for m in (0, 1.2, 2.4, 3.6)])
    labels = np.repeat(range(4), 100)
    X[:, 1] += rng.normal(0, 2, 400)
    Xc = X - X.mean(0)
    U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    P = Xc @ Vt[:2].T
    var = S ** 2 / (S ** 2).sum()
    for k, (n, c) in enumerate(zip(CLASSES, CLASS_COLORS)):
        ax.scatter(*P[labels == k].T, s=4, color=c, lw=0, label=n)
    ax.set_xlabel(f"PC 1 ({100 * var[0]:.0f} % var.)")
    ax.set_ylabel(f"PC 2 ({100 * var[1]:.0f} % var.)")
    ax.legend(ncols=4, loc="lower left", bbox_to_anchor=(0, 1), handletextpad=0.1,
              columnspacing=0.8, markerscale=2)


def _landscape():
    a, b = np.meshgrid(np.linspace(-1, 1, 121), np.linspace(-1, 1, 121))
    z = 0.6 * (a ** 2 + 1.6 * b ** 2) + 0.15 * np.sin(6 * a) * np.cos(5 * b) + 0.3 * a * b + 1.2
    return a, b, z


@recipe("Loss landscape (2D contour)", aspect=0.9)
def loss_landscape(fig):
    ax = fig.subplots()
    a, b, z = _landscape()
    cs = ax.contourf(a, b, z, levels=14, cmap="viridis_r")
    ax.contour(a, b, z, levels=14, colors="white", linewidths=0.3)
    ax.plot(0, 0, "*", color="white", ms=8, mec=pp.TEXT, mew=0.5)
    ax.set_xlabel(r"Direction $\delta$")
    ax.set_ylabel(r"Direction $\eta$")
    ax.set_aspect("equal")
    cb = fig.colorbar(cs, ax=ax, pad=0.02)
    cb.set_label("Training loss")
    cb.outline.set_visible(False)


@recipe("Loss landscape (3D surface)", aspect=1.0)
def loss_surface_3d(fig):
    ax = fig.add_subplot(projection="3d")
    a, b, z = _landscape()
    ax.plot_surface(a, b, z, cmap="viridis_r", rstride=3, cstride=3, lw=0.1,
                    edgecolor="white", antialiased=True)
    ax.view_init(elev=32, azim=-55)
    ax.set_xlabel(r"$\delta$", labelpad=-8)
    ax.set_ylabel(r"$\eta$", labelpad=-8)
    ax.set_zlabel("Loss", labelpad=-6)
    ax.tick_params(pad=-3)
    ax.set_xticks([-1, 0, 1]); ax.set_yticks([-1, 0, 1]); ax.set_zticks([1.5, 2.5])
    ax.set_box_aspect((1, 1, 0.6), zoom=0.8)  # Leave room for projected axis labels.
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.set_facecolor("white")
        axis.pane.set_edgecolor(pp.GRID)


@recipe("Parallel coordinates (hyperparameter search)", width="full", aspect=0.36)
def parallel_coords(fig):
    ax = fig.subplots()
    rng = np.random.default_rng(3)
    dims = ["Learning rate", "Batch size", "Dropout", "Warmup steps", "Val. acc. (%)"]
    n = 40
    D = np.c_[rng.uniform(-5, -2, n), rng.choice([32, 64, 128, 256], n),
              rng.uniform(0, 0.5, n), rng.uniform(0, 2000, n)]
    acc = 70 - 8 * (D[:, 0] + 3.5) ** 2 - 15 * (D[:, 2] - 0.15) ** 2 + rng.normal(0, 1, n)
    D = np.c_[D[:, 0], np.log2(D[:, 1]), D[:, 2:], acc]
    # axes span the search space (not the observed min/max) with round ends
    lo = np.array([-5, 5, 0, 0, np.floor(acc.min() / 5) * 5])
    hi = np.array([-2, 8, 0.5, 2000, np.ceil(acc.max() / 5) * 5])
    ends = [("$10^{-5}$", "$10^{-2}$"), ("32", "256"), ("0", "0.5"), ("0", "2k"),
            (f"{lo[4]:.0f}", f"{hi[4]:.0f}")]
    N = (D - lo) / (hi - lo)
    order = np.argsort(acc)
    top = acc >= np.sort(acc)[-5]
    for i in order:
        ax.plot(range(len(dims)), N[i], color=pp.FOCAL if top[i] else "#C8C8C8",
                lw=1.2 if top[i] else 0.6, zorder=3 if top[i] else 1)
    for k in range(len(dims)):
        ax.axvline(k, color=pp.TEXT, lw=0.6)
        for v, va in ((0, "top"), (1, "bottom")):
            ax.annotate(ends[k][v], (k, v), xytext=(0, -3 if v == 0 else 3),
                        textcoords="offset points", ha="center", va=va,
                        fontsize=plt.rcParams["xtick.labelsize"], color=pp.NEUTRAL)
    ax.set_xticks(range(len(dims)), dims)
    ax.xaxis.tick_top()
    ax.tick_params(axis="x", length=0, pad=12)
    ax.set_yticks([])
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlim(-0.15, len(dims) - 0.85)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.text(1.0, -0.13, "blue = top 5 runs", transform=ax.transAxes, ha="right",
            color=pp.FOCAL, fontsize=plt.rcParams["legend.fontsize"])


@recipe("Radar chart (few axes only)", aspect=1.08)
def radar(fig):
    ax = fig.add_subplot(projection="polar")
    skills = ["Math", "Code", "Reasoning", "Knowledge", "Safety"]
    vals = {"Base-A": [62, 55, 60, 70, 75], "Ours": [74, 68, 71, 72, 80]}
    ang = np.linspace(0, 2 * np.pi, len(skills), endpoint=False)
    for n, c in zip(vals, [pp.NEUTRAL, pp.FOCAL]):
        v = np.r_[vals[n], vals[n][0]]
        a = np.r_[ang, ang[0]]
        ax.plot(a, v, color=c, lw=1.3, label=n)
        ax.fill(a, v, color=c, alpha=0.12)
    ax.set_xticks(ang, skills)
    ax.set_ylim(40, 85)
    ax.set_yticks([50, 65, 80], ["50", "65", "80"], color=pp.NEUTRAL)
    ax.set_rlabel_position(90 / len(skills))
    ax.tick_params(axis="x", pad=2)
    ax.spines["polar"].set_visible(False)
    ax.grid(color=pp.GRID, lw=0.6)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.06), ncols=2)

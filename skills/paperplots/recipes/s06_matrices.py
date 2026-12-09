"""6. Grids and matrices: heatmaps."""
import matplotlib.pyplot as plt
import numpy as np

import paperplots as pp
from _registry import recipe


def _colorbar(fig, im, ax, label):
    cb = fig.colorbar(im, ax=ax, pad=0.02, fraction=0.05)
    cb.set_label(label)
    cb.outline.set_visible(False)
    return cb


@recipe("Heatmap (values in cells)", aspect=0.7)
def heatmap(fig):
    ax = fig.subplots()
    M = np.array([[71.2, 68.0, 64.1, 60.3], [73.5, 70.2, 66.0, 61.1],
                  [74.1, 72.8, 69.4, 63.0]])
    im, cb = pp.annotated_heatmap(ax, M, ["1B", "7B", "13B"], ["2k", "4k", "8k", "16k"],
                              cmap="Blues", center=None, fmt="{:.1f}")
    ax.set_xlabel("Context length")
    ax.set_ylabel("Model size")
    cb.set_label("Accuracy (%)")


@recipe("Confusion matrix (row-normalized)", aspect=0.85)
def confusion(fig):
    ax = fig.subplots()
    cls = ["cat", "dog", "fox", "owl"]
    C = np.array([[88, 7, 4, 1], [9, 85, 5, 1], [10, 12, 76, 2], [1, 2, 1, 96]])
    R = 100 * C / C.sum(1, keepdims=True)
    im, cb = pp.annotated_heatmap(ax, R, cls, cls, cmap="Blues", center=None, fmt="{:.0f}")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    cb.set_label("% of true class")


@recipe("Attention map (token × token)", aspect=0.9)
def attention_map(fig):
    ax = fig.subplots()
    toks = ["The", "cat", "sat", "on", "the", "mat", "."]
    n = len(toks)
    rng = np.random.default_rng(0)
    A = np.tril(rng.random((n, n)) ** 3 + np.eye(n) * 0.5)
    A[5, 1] += 1.5                                  # "mat" attends to "cat"
    A /= A.sum(1, keepdims=True)
    A[np.triu_indices(n, 1)] = np.nan               # causal mask: blank, not 0
    im = ax.imshow(A, cmap="Greys", vmin=0, vmax=1)
    ax.set_xticks(range(n), toks, rotation=45, ha="right", rotation_mode="anchor")
    ax.set_yticks(range(n), toks)
    ax.set_xlabel("Key")
    ax.set_ylabel("Query")
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)
    _colorbar(fig, im, ax, "Attention weight")


@recipe("Correlation matrix (diverging at 0)", aspect=0.9)
def correlation(fig):
    ax = fig.subplots()
    names = ["MMLU", "GSM8K", "HumanEval", "ARC", "TruthfulQA"]
    rng = np.random.default_rng(1)
    X = rng.normal(size=(40, 5)) @ np.array([[1, .6, .4, .7, -.2], [0, .8, .5, .2, .1],
                                              [0, 0, .8, .1, 0], [0, 0, 0, .6, .1],
                                              [0, 0, 0, 0, .9]])
    R = np.corrcoef(X.T)
    R[np.triu_indices(5, 1)] = np.nan               # show each pair once
    im, cb = pp.annotated_heatmap(ax, R, names, names, cmap="RdBu_r", center=0.0, fmt="{:.2f}")
    im.set_clim(-1, 1)
    ax.spines[:].set_visible(False)
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
    cb.set_label("Pearson r")


@recipe("Ablation heatmap (Δ vs full model)", width="full", aspect=0.3)
def ablation_heatmap(fig):
    ax = fig.subplots()
    rows = ["− attention bias", "− data aug.", "− LR warmup", "− EMA"]
    cols = ["MMLU", "GSM8K", "HumanEval", "ARC-C", "Avg."]
    D = np.array([[-3.1, -5.4, -2.2, -1.8], [-1.2, -2.9, -4.6, -0.9],
                  [-0.8, -1.5, -1.1, -0.6], [-0.3, -0.6, -0.2, -0.4]])
    D = np.c_[D, D.mean(1)]
    # all drops: one-sided, so a sequential map (darker = bigger drop)
    im, cb = pp.annotated_heatmap(ax, D, rows, cols, cmap="Reds_r", center=None, fmt="{:.1f}")
    ax.axvline(3.5, color="white", lw=3)
    cb.set_label("Δ accuracy (pts)")


@recipe("Hyperparameter grid (best cell marked)", aspect=0.85)
def hparam_grid(fig):
    ax = fig.subplots()
    lrs = ["1e-4", "3e-4", "1e-3", "3e-3"]
    bss = ["64", "128", "256", "512"]
    M = np.array([[61.2, 63.0, 63.8, 62.1], [64.1, 66.3, 67.0, 65.2],
                  [63.5, 66.9, 68.4, 66.0], [58.0, 61.5, 63.2, 60.9]])
    best = M == M.max()
    im, cb = pp.annotated_heatmap(ax, M, lrs, bss, cmap="Blues", center=None, fmt="{:.1f}",
                                  bold_mask=best)
    i, j = np.argwhere(best)[0]
    ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec=pp.TEXT, lw=1.2))
    ax.set_xlabel("Batch size")
    ax.set_ylabel("Learning rate")
    cb.set_label("Val. accuracy (%)")


@recipe("Clustered heatmap (with dendrogram)", aspect=0.9, needs=("scipy",))
def clustered_heatmap(fig):
    from scipy.cluster.hierarchy import dendrogram, leaves_list, linkage
    rng = np.random.default_rng(2)
    genes = [f"g{i}" for i in range(12)]
    X = np.r_[rng.normal(1, .4, (4, 6)), rng.normal(-1, .4, (4, 6)), rng.normal(0, .4, (4, 6))]
    X[:, 3:] *= -1
    X = X[rng.permutation(12)]
    Z = linkage(X, "average", metric="correlation")
    order = leaves_list(Z)
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 4, 0.2])
    axd, ax, cax = (fig.add_subplot(g) for g in gs)
    dendrogram(Z, ax=axd, orientation="left", color_threshold=0, above_threshold_color=pp.TEXT,
               no_labels=True)
    axd.invert_yaxis()
    axd.axis("off")
    im = ax.imshow(X[order], cmap="RdBu_r", vmin=-2, vmax=2, aspect="auto")
    ax.set_yticks(range(12), [genes[i] for i in order])
    ax.yaxis.tick_right()
    ax.set_xticks(range(6), [f"s{j}" for j in range(6)])
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("z-score")
    cb.outline.set_visible(False)
    fig.get_layout_engine().set(wspace=0.0)


@recipe("Similarity matrix (layer × layer CKA)", aspect=0.9)
def similarity(fig):
    ax = fig.subplots()
    L = 24
    i, j = np.meshgrid(np.arange(L), np.arange(L))
    S = np.exp(-np.abs(i - j) / 6) * (0.75 + 0.25 * ((i > 16) == (j > 16)))
    np.fill_diagonal(S, 1)
    im = ax.imshow(S, cmap="magma", vmin=0, vmax=1, origin="lower")
    ax.set_xticks([0, 5, 11, 17, 23], ["1", "6", "12", "18", "24"])
    ax.set_yticks([0, 5, 11, 17, 23], ["1", "6", "12", "18", "24"])
    ax.set_xlabel("Layer (model A)")
    ax.set_ylabel("Layer (model B)")
    ax.spines[:].set_visible(False)
    _colorbar(fig, im, ax, "Linear CKA")

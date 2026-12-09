"""9. Interpretability and attribution (circuit diagrams are diagrams, not
plots: not covered)."""
import matplotlib.pyplot as plt
import numpy as np

import paperplots as pp
from _data import scene
from _registry import recipe


def _blob(mask, sigma=6):
    """Smooth heat map peaked on the object (placeholder attribution)."""
    yy, xx = np.nonzero(mask)
    cy, cx = yy.mean(), xx.mean()
    y, x = np.mgrid[0:mask.shape[0], 0:mask.shape[1]]
    h = np.exp(-((y - cy) ** 2 + (x - cx) ** 2) / (2 * (2 * sigma) ** 2))
    return h / h.max()


def _image_axes(axes):
    for ax in np.ravel(axes):
        ax.set_xticks([]); ax.set_yticks([])
        ax.spines[:].set_visible(False)


@recipe("Saliency map (input | map | overlay)", width="full", aspect=0.36)
def saliency(fig):
    axes = fig.subplots(1, 3)
    img, mask = scene(1)
    rng = np.random.default_rng(0)
    sal = np.abs(_blob(mask, 4) * (1 + rng.normal(0, 0.6, mask.shape)))
    sal /= sal.max()
    axes[0].imshow(img); axes[0].set_title("Input", loc="center")
    im = axes[1].imshow(sal, cmap="inferno", vmin=0, vmax=1)
    axes[1].set_title("Gradient saliency", loc="center")
    axes[2].imshow(img.mean(-1), cmap="gray", vmin=0, vmax=1)   # grey base: colour = map only
    axes[2].imshow(sal, cmap="inferno", alpha=0.7 * sal, vmin=0, vmax=1)
    axes[2].set_title("Overlay", loc="center")
    _image_axes(axes)
    cb = fig.colorbar(im, ax=axes, fraction=0.03, pad=0.01)
    cb.set_label("Attribution")
    cb.outline.set_visible(False)


@recipe("Grad-CAM overlay (per class)", width="full", aspect=0.36)
def grad_cam(fig):
    axes = fig.subplots(1, 3)
    img, mask = scene(2)
    cam_obj = _blob(mask, 5)
    cam_sky = np.zeros_like(cam_obj)
    cam_sky[:30] = np.linspace(1, 0.2, 30)[:, None]
    axes[0].imshow(img); axes[0].set_title("Input", loc="center")
    for ax, cam, name in [(axes[1], cam_obj, '"car" (p = 0.81)'),
                          (axes[2], cam_sky, '"sky" (p = 0.12)')]:
        ax.imshow(img)
        ax.imshow(cam, cmap="inferno", alpha=0.5, vmin=0, vmax=1)   # not jet: false edges
        ax.set_title(f"Grad-CAM: {name}", loc="center")
    _image_axes(axes)


@recipe("Token highlight (importance per word)", width="full", aspect=0.13)
def token_highlight(fig):
    ax = fig.subplots()
    toks = "The film was not bad at all , in fact the acting was superb".split()
    w = np.array([0, .1, 0, .7, -.6, .1, .3, 0, 0, .2, 0, .1, 0, .9])
    assert len(w) == len(toks)
    norm = plt.Normalize(-1, 1)
    cmap = plt.get_cmap("RdBu_r")
    r = fig.canvas.get_renderer()
    x = 0.0
    for t, v in zip(toks, w):
        txt = ax.text(x, 0.6, t, transform=ax.transAxes, va="center",
                      bbox=dict(boxstyle="round,pad=0.18", fc=cmap(norm(v * 0.8)), ec="none"))
        bb = txt.get_window_extent(r).transformed(ax.transAxes.inverted())
        x += bb.width + 0.012
    ax.axis("off")
    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    cb = fig.colorbar(sm, ax=ax, orientation="horizontal", fraction=0.12, pad=0.02,
                      aspect=40, shrink=0.5)
    cb.set_label("Attribution (− negative, + positive sentiment)")
    cb.set_ticks([-1, 0, 1], labels=["−1", "0", "1"])
    cb.outline.set_visible(False)


@recipe("Feature visualization grid (neurons)", width="full", aspect=0.28)
def feature_viz(fig):
    axes = fig.subplots(1, 6)
    y, x = np.mgrid[0:48, 0:48] / 48
    for k, ax in enumerate(axes):
        f1, f2, ph = 3 + k, 2 + (k * 3) % 5, k * 0.9
        img = np.stack([0.5 + 0.5 * np.sin(2 * np.pi * (f1 * x + ph)),
                        0.5 + 0.5 * np.sin(2 * np.pi * (f2 * y + f1 * x * 0.3)),
                        0.5 + 0.5 * np.cos(2 * np.pi * (f1 * x * y + ph))], -1)
        ax.imshow(img)
        ax.set_title(f"unit {17 * k + 3}", loc="center",
                     fontsize=plt.rcParams["legend.fontsize"])
    _image_axes(axes)


@recipe("Probing accuracy vs layer")
def probing(fig):
    ax = fig.subplots()
    L = np.arange(0, 25)
    rng = np.random.default_rng(3)
    for name, peak, c in [("Syntax (POS)", 7, pp.NEUTRAL), ("Semantics (NER)", 15, pp.FOCAL)]:
        mean = 55 + 35 * np.exp(-((L - peak) / 7) ** 2)
        runs = mean + rng.normal(0, 1.2, (5, len(L)))
        pp.line_with_band(ax, L, runs, name, c, band="std")
    ax.axhline(50, color=pp.NEUTRAL, ls=":", lw=0.7)
    ax.text(24, 49, "majority class", ha="right", va="top", color=pp.NEUTRAL,
            fontsize=plt.rcParams["xtick.labelsize"])
    ax.set_ylim(44, 100)
    ax.set_xlabel("Layer")
    ax.set_ylabel("Linear probe accuracy (%)")
    ax.legend(loc="lower left", ncols=2, bbox_to_anchor=(0, 1))


@recipe("Logit lens (top token per layer)", width="full", aspect=0.42)
def logit_lens(fig):
    ax = fig.subplots()
    pos = ["The", "capital", "of", "France", "is"]
    layers = np.arange(0, 24, 3)
    vocab = [["the", "city", "a", "the", "the"], ["the", "city", "the", "is", "a"],
             ["first", "city", "the", "'s", "located"], ["first", "city", "France", "is", "in"],
             ["city", "of", "France", ",", "the"], ["city", "of", "France", ",", "Paris"],
             ["capital", "of", "France", "is", "Paris"], ["capital", "of", "France", "is", "Paris"]]
    rng = np.random.default_rng(4)
    P = np.clip(np.linspace(0.05, 0.9, len(layers))[:, None]
                + rng.normal(0, 0.08, (len(layers), 5)), 0.02, 0.98)
    im = ax.imshow(P, cmap="Blues", vmin=0, vmax=1, aspect="auto", origin="lower")
    for i in range(len(layers)):
        for j in range(len(pos)):
            ax.text(j, i, vocab[i][j], ha="center", va="center",
                    color=pp._ink(im.cmap(P[i, j])), fontsize=plt.rcParams["xtick.labelsize"])
    ax.set_xticks(range(len(pos)), pos)
    ax.set_yticks(range(len(layers)), layers)
    ax.set_xlabel("Input position (cell = predicted next token)")
    ax.set_ylabel("Layer")
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)
    cb = fig.colorbar(im, ax=ax, pad=0.01, fraction=0.04)
    cb.set_label("p(top token)")
    cb.outline.set_visible(False)


@recipe("Activation patching heatmap (layer × position)", width="full", aspect=0.4)
def activation_patching(fig):
    ax = fig.subplots()
    pos = ["<s>", "When", "Mary", "and", "John", "went", "to", "the", "store", ",",
           "John", "gave"]
    L = 12
    E = np.zeros((L, len(pos)))
    E[:5, 2] = np.linspace(0.8, 0.3, 5)          # subject token, early layers
    E[6:10, 10] = [0.4, 0.7, 0.9, 0.6]           # repeated name, middle layers
    E[9:, -1] = [0.5, 0.8, 0.95]                 # final position, late layers
    E += np.random.default_rng(5).normal(0, 0.03, E.shape)
    v = np.abs(E).max()
    im = ax.imshow(E, cmap="RdBu_r", vmin=-v, vmax=v, aspect="auto", origin="lower")
    ax.set_xticks(range(len(pos)), pos, rotation=40, ha="right", rotation_mode="anchor")
    ax.set_yticks(range(0, L, 2))
    ax.set_xlabel("Patched position")
    ax.set_ylabel("Layer")
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)
    cb = fig.colorbar(im, ax=ax, pad=0.01, fraction=0.04)
    cb.set_label("Logit diff. recovered")
    cb.outline.set_visible(False)

"""10. Qualitative figures: images, examples, failures."""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgb
from matplotlib.patches import FancyBboxPatch, Rectangle

import paperplots as pp
from _data import degrade, scene
from _registry import recipe


def _clean(axes):
    for ax in np.ravel(axes):
        ax.set_xticks([]); ax.set_yticks([])
        ax.spines[:].set_visible(False)


@recipe("Image grid (samples)", width="full", aspect=0.34)
def image_grid(fig):
    axes = fig.subplots(2, 6)
    for k, ax in enumerate(axes.flat):
        ax.imshow(scene(k)[0])
    _clean(axes)
    fig.get_layout_engine().set(w_pad=0.005, h_pad=0.005, wspace=0, hspace=0)


@recipe("Side-by-side comparison (rows = examples)", width="full", aspect=0.42)
def side_by_side(fig):
    cols = ["Input", "Base-A", "Base-B", "Ours", "Ground truth"]
    axes = fig.subplots(2, len(cols))
    for r in range(2):
        gt, _ = scene(10 + r)
        ims = [degrade(gt, r, 3, 0.08), degrade(gt, r + 1, 2, 0.05),
               degrade(gt, r + 2, 1, 0.04), degrade(gt, r + 3, 0, 0.015), gt]
        for c, im in enumerate(ims):
            axes[r, c].imshow(im)
    _clean(axes)
    for c, name in enumerate(cols):
        axes[0, c].set_title(name, loc="center",
                             color=pp.FOCAL if name == "Ours" else pp.TEXT)
    for ax in axes[:, cols.index("Ours")]:             # frame our column
        for s in ax.spines.values():
            s.set_visible(True); s.set_edgecolor(pp.FOCAL); s.set_linewidth(1.5)
    fig.get_layout_engine().set(w_pad=0.01, h_pad=0.01, wspace=0, hspace=0)


@recipe("Zoom-in inset on an image", aspect=1.0)
def zoom_inset_image(fig):
    ax = fig.subplots()
    img, mask = scene(0, size=160)
    ax.imshow(img)
    yy, xx = np.nonzero(mask)
    x0, y0 = xx.min() - 4, yy.min() - 4
    ins = pp.zoom_inset(ax, [0.66, 0.02, 0.32, 0.42], (x0, x0 + 30), (y0 + 30, y0),
                        color=pp.FOCAL)
    ins.imshow(img)
    ins.set_xticks([]); ins.set_yticks([])
    for s in ins.spines.values():
        s.set_linewidth(1.2)
    ax.set_xticks([]); ax.set_yticks([])
    ax.spines[:].set_visible(False)


@recipe("Failure cases (prediction vs truth)", width="full", aspect=0.34)
def failure_cases(fig):
    axes = fig.subplots(1, 4)
    cases = [("cat", "dog"), ("truck", "car"), ("owl", "rock"), ("boat", "ship")]
    for k, (ax, (pred, gt)) in enumerate(zip(axes, cases)):
        ax.imshow(scene(20 + k)[0])
        ax.set_title(f"pred: {pred}  |  true: {gt}", loc="center",
                     fontsize=plt.rcParams["legend.fontsize"], color="#A33A3A")
    _clean(axes)


@recipe("Video frame strip (time →)", width="full", aspect=0.22)
def video_strip(fig):
    axes = fig.subplots(1, 6)
    base, _ = scene(30)
    for k, ax in enumerate(axes):
        ax.imshow(np.roll(base, shift=k * 6, axis=1))
        ax.set_title(f"t = {k * 0.5:.1f} s", loc="center",
                     fontsize=plt.rcParams["legend.fontsize"])
    _clean(axes)


@recipe("Prompt + output box (LLM example)", width="full", aspect=0.42)
def prompt_box(fig):
    ax = fig.subplots()
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.axis("off")
    fs = plt.rcParams["legend.fontsize"]
    boxes = [(0.68, 0.30, "#F4F4F4", pp.NEUTRAL, "Prompt",
              "A train leaves at 3:40 pm; the trip takes 2 h 35 min. When does it arrive?"),
             (0.35, 0.29, "#FBEDEC", "#A33A3A", "Base-A (wrong)",
              "3:40 + 2:35 = 5:75, so it arrives at 5:75 pm."),
             (0.02, 0.29, "#EEF0FB", pp.FOCAL, "Ours (correct)",
              "3:40 + 2:00 = 5:40; 5:40 + 0:35 = 6:15. It arrives at 6:15 pm.")]
    for y, h, fc, ec, title, body in boxes:
        ax.add_patch(FancyBboxPatch((0.005, y), 0.99, h,
                                    boxstyle="round,pad=0,rounding_size=0.02",
                                    fc=fc, ec=ec, lw=0.8))
        ax.text(0.02, y + h - 0.05, title, weight="bold", va="top", color=ec, fontsize=fs)
        ax.text(0.02, y + h - 0.16, body, va="top", fontsize=fs)


@recipe("Segmentation + detection overlay", width="full", aspect=0.36)
def seg_det_overlay(fig):
    axes = fig.subplots(1, 3)
    img, mask = scene(2, size=128)       # an object that contrasts with the ground
    yy, xx = np.nonzero(mask)
    sky = np.zeros_like(mask)
    sky[:60] = True
    axes[0].imshow(img); axes[0].set_title("Input", loc="center")
    seg = np.zeros(mask.shape + (4,))
    seg[sky] = (*to_rgb(pp.OKABE_ITO[5]), 0.45)
    seg[mask] = (*to_rgb(pp.OKABE_ITO[3]), 0.6)
    axes[1].imshow(img); axes[1].imshow(seg)
    axes[1].contour(mask, levels=[0.5], colors="white", linewidths=0.8)
    axes[1].set_title("Segmentation", loc="center")
    axes[2].imshow(img)
    x0, y0, w, h = xx.min(), yy.min(), np.ptp(xx), np.ptp(yy)
    axes[2].add_patch(Rectangle((x0, y0), w, h, fill=False, ec=pp.OKABE_ITO[3], lw=1.3))
    axes[2].text(x0, y0 - 2, "car 0.92", color="white", va="bottom",
                 fontsize=plt.rcParams["xtick.labelsize"],
                 bbox=dict(fc=pp.OKABE_ITO[3], ec="none", pad=1))
    axes[2].set_title("Detection", loc="center")
    _clean(axes)


@recipe("Point cloud (3D)", aspect=1.0)
def point_cloud(fig):
    ax = fig.add_subplot(projection="3d")
    rng = np.random.default_rng(6)
    u, v = rng.uniform(0, 2 * np.pi, 2500), rng.uniform(0, np.pi, 2500)
    x, y, z = np.cos(u) * np.sin(v), np.sin(u) * np.sin(v), 0.6 * np.cos(v)
    ax.scatter(x, y, z, c=z, cmap="viridis", s=0.8, lw=0, depthshade=False, rasterized=True)
    ax.set_box_aspect((1, 1, 0.6))
    ax.view_init(elev=22, azim=35)
    ax.set_axis_off()


@recipe("Depth map + optical flow", width="full", aspect=0.36)
def depth_flow(fig):
    axes = fig.subplots(1, 3)
    img, mask = scene(7, size=96)
    y, _ = np.mgrid[0:96, 0:96] / 96
    depth = np.where(y > 0.55, 1 / (y + 0.05), 40)
    depth[mask] = 2.5
    axes[0].imshow(img); axes[0].set_title("Input", loc="center")
    im = axes[1].imshow(depth, cmap="magma_r", vmin=0, vmax=10)
    axes[1].set_title("Depth (m)", loc="center")
    cb = fig.colorbar(im, ax=axes[1], fraction=0.046, pad=0.02)
    cb.outline.set_visible(False)
    yy, xx = np.mgrid[4:96:8, 4:96:8]
    u = np.where(mask[yy, xx], 3.0, 0.4)
    axes[2].imshow(img.mean(-1), cmap="gray", vmin=0, vmax=1.4)
    axes[2].quiver(xx, yy, u, np.zeros_like(u), color="#FFD23F", angles="xy",
                   scale_units="xy", scale=0.4, width=0.015)
    axes[2].set_title("Optical flow", loc="center")
    _clean(axes)

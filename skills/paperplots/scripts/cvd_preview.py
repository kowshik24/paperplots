"""Show a figure as readers with colour-vision deficiencies (and greyscale
printers) see it, side by side, so series that merge can be spotted.

    python cvd_preview.py fig.png            # writes fig_cvd.png next to it
    python cvd_preview.py fig.png -o out.png

Simulation: Machado, Oliveira & Fernandes (2009), severity 1.0, applied in
linear RGB. Needs only matplotlib and numpy.
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

MACHADO = {
    "Deuteranopia (~5% of men)": [[0.367322, 0.860646, -0.227968],
                                  [0.280085, 0.672501, 0.047413],
                                  [-0.011820, 0.042940, 0.968881]],
    "Protanopia (~1% of men)": [[0.152286, 1.052583, -0.204868],
                                [0.114503, 0.786281, 0.099216],
                                [-0.003882, -0.048116, 1.051998]],
    "Tritanopia (rare)": [[1.255528, -0.076749, -0.178779],
                          [-0.078411, 0.930809, 0.147602],
                          [0.004733, 0.691367, 0.303900]],
}


def _to_linear(c):
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def _to_srgb(c):
    c = np.clip(c, 0, 1)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - 0.055)


def simulate(rgb):
    """rgb: float array (h, w, 3) in [0, 1]. Returns {name: image}."""
    lin = _to_linear(rgb)
    out = {"Original": rgb}
    for name, m in MACHADO.items():
        out[name] = _to_srgb(lin @ np.asarray(m).T)
    grey = _to_srgb(lin @ np.array([0.2126, 0.7152, 0.0722]))
    out["Greyscale print"] = np.repeat(grey[..., None], 3, axis=2)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("png", type=Path)
    ap.add_argument("-o", "--out", type=Path)
    a = ap.parse_args()
    img = plt.imread(a.png)[..., :3].astype(float)
    if img.max() > 1:
        img /= 255
    views = simulate(img)
    h, w = img.shape[:2]
    fig_w = 8.0
    fig, axes = plt.subplots(len(views), 1, figsize=(fig_w, fig_w * h / w * len(views) * 1.12))
    for ax, (name, im) in zip(axes, views.items()):
        ax.imshow(im)
        ax.set_title(name, loc="left", fontsize=9)
        ax.axis("off")
    out = a.out or a.png.with_name(a.png.stem + "_cvd.png")
    fig.savefig(out, dpi=200, bbox_inches="tight")
    print(out)


if __name__ == "__main__":
    main()

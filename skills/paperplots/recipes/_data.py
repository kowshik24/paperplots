"""Placeholder images for the image recipes (procedural, no downloads).
Replace with your own images: any (H, W, 3) float array in [0, 1]."""
import numpy as np


def scene(seed=0, size=96):
    """A simple outdoor-like picture: sky, ground, sun, one object. Returns
    (image, object_mask)."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:size, 0:size] / size
    horizon = 0.55 + 0.05 * np.sin(6 * x[0] + seed)
    sky = np.stack([0.55 + 0.3 * y, 0.7 + 0.2 * y, 0.95 - 0.1 * y], -1)
    ground = np.stack([0.35 + 0.1 * y, 0.55 - 0.1 * y, 0.25 + 0 * y], -1)
    img = np.where((y > horizon)[..., None], ground, sky)
    sx, sy = rng.uniform(0.15, 0.85), rng.uniform(0.1, 0.3)
    sun = (x - sx) ** 2 + (y - sy) ** 2 < 0.006
    img[sun] = [1.0, 0.85, 0.4]
    ox, oy, r = rng.uniform(0.3, 0.7), rng.uniform(0.6, 0.75), rng.uniform(0.1, 0.16)
    mask = ((x - ox) / r) ** 2 + ((y - oy) / (0.7 * r)) ** 2 < 1
    col = rng.uniform(0.2, 0.9, 3)
    img[mask] = col * (0.8 + 0.2 * y[mask, None])
    img += rng.normal(0, 0.015, img.shape)
    return np.clip(img, 0, 1), mask


def degrade(img, seed=0, blur=2, noise=0.05):
    """A worse reconstruction of img (box-blurred + noisy), for baselines."""
    out = img.copy()
    if blur:
        k = np.ones(2 * blur + 1) / (2 * blur + 1)
        for ax in (0, 1):
            out = np.apply_along_axis(
                lambda v: np.convolve(np.pad(v, blur, mode="edge"), k, "valid"), ax, out)
    return np.clip(out + np.random.default_rng(seed).normal(0, noise, img.shape), 0, 1)

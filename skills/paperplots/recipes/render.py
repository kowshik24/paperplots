"""Render recipes: one PNG/PDF each under recipes/out/, plus a contact
sheet per section in gallery/catalog/ for looking at them all at once.

    python recipes/render.py            # everything
    python recipes/render.py s05 s14    # some sections
"""
import importlib
import importlib.util
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import paperplots as pp  # noqa: E402
from _registry import RECIPES  # noqa: E402

VENUE = "icml"
SECTIONS = sorted(p.stem for p in HERE.glob("s[0-9][0-9]_*.py"))


def load(sections=None):
    for s in sections or SECTIONS:
        importlib.import_module(s)
    return {k: v for k, v in RECIPES.items()
            if not sections or v["section"] in sections}


def available(r):
    return all(importlib.util.find_spec(m) for m in r["needs"])


def build(r):
    """Figure for a figure recipe (caller closes it)."""
    pp.set_style(VENUE)
    fig = plt.figure(figsize=pp.figsize(VENUE, r["width"], r["aspect"]))
    r["fn"](fig)
    return fig


def contact_sheet(section, tiles, out):
    """Tiles at their printed size on a page as wide as the venue's text:
    full-width figures take a row, half-width ones sit two to a row."""
    full, half = pp.VENUES[VENUE]["full"], pp.VENUES[VENUE]["half"]
    gap, title_h, margin = full - 2 * half, 0.22, 0.3
    rows, pending = [], []
    for title, png, width in tiles:
        if width == "full":
            rows.append([(title, png, full)])
        else:
            pending.append((title, png, half))
            if len(pending) == 2:
                rows.append(pending)
                pending = []
    if pending:
        rows.append(pending)
    imgs = {png: plt.imread(png) for row in rows for _, png, _ in row}
    heights = [max(w * imgs[png].shape[0] / imgs[png].shape[1] for _, png, w in row) + title_h
               for row in rows]
    W, H = full + 2 * margin, sum(heights) + 2 * margin + 0.3
    fig = plt.figure(figsize=(W, H), layout="none")
    fig.text(0.5, 1 - 0.2 / H, section, ha="center", va="top", fontsize=10, weight="bold")
    y = H - margin - 0.3
    for row, rh in zip(rows, heights):
        x = margin
        for title, png, w in row:
            img = imgs[png]
            h = w * img.shape[0] / img.shape[1]
            ax = fig.add_axes([x / W, (y - title_h - h) / H, w / W, h / H])
            ax.imshow(img, interpolation="lanczos")
            ax.axis("off")
            fig.text((x + w / 2) / W, (y - 0.04) / H, title, ha="center", va="top",
                     fontsize=7, color="#555555")
            x += w + gap
        y -= rh
    fig.savefig(out, dpi=130)       # 6 pt text stays legible; no palette tricks (they shift colours)
    plt.close(fig)


def main(sections):
    recipes = load(sections)
    outdir = HERE / "out"
    catdir = HERE.parent / "gallery" / "catalog"
    outdir.mkdir(exist_ok=True)
    catdir.mkdir(parents=True, exist_ok=True)
    by_section = {}
    for key, r in recipes.items():
        name = key.split(".", 1)[1]
        if not available(r):
            print(f"skip {key}: needs {', '.join(r['needs'])}")
            continue
        if r["kind"] == "table":
            (outdir / f"{r['section']}_{name}.tex").write_text(r["fn"]())
            continue
        fig = build(r)
        stem = outdir / f"{r['section']}_{name}"
        issues = pp.save(fig, str(stem))
        plt.close(fig)
        by_section.setdefault(r["section"], []).append(
            (r["title"] + (" [!]" if issues else ""), f"{stem}.png", r["width"]))
    for sec, pngs in by_section.items():
        contact_sheet(sec, pngs, catdir / f"{sec}.png")
        print("wrote", catdir / f"{sec}.png")


if __name__ == "__main__":
    main(sys.argv[1:] or None)

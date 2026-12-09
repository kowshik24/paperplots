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


def contact_sheet(section, pngs, out):
    n = len(pngs)
    cols = 4
    rows = -(-n // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3.4, rows * 2.9),
                             layout="constrained", squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, (title, png) in zip(axes.flat, pngs):
        ax.imshow(plt.imread(png))
        ax.set_title(title, fontsize=9, loc="center")
    fig.suptitle(section, fontsize=11)
    fig.savefig(out, dpi=110)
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
            (r["title"] + (" [!]" if issues else ""), f"{stem}.png"))
    for sec, pngs in by_section.items():
        contact_sheet(sec, pngs, catdir / f"{sec}.png")
        print("wrote", catdir / f"{sec}.png")


if __name__ == "__main__":
    main(sys.argv[1:] or None)

"""
paperplots: publication figures in the NeurIPS / ICML / ICLR look.

Usage
-----
    import paperplots as pp
    pp.set_style("neurips")                       # fonts, sizes, ticks, spines
    fig, ax = plt.subplots(figsize=pp.figsize("neurips", "full", aspect=0.4))
    pp.grouped_bars(ax, groups, {"Ours": [...], "Model A": [...]}, focal="Ours")
    pp.save(fig, "fig_benchmark")                 # writes .pdf and .png

Design rules baked in
---------------------
* Figure width = the venue's real text or column width, so text prints at its
  true size (no rescaling in LaTeX; use \\includegraphics without width= or
  with width=\\linewidth for the matching size).
* Three font sizes only: labels/titles, legend/annotations, ticks.
* Open frame (left + bottom spines), outward ticks, frameless legends.
* The method you propose is the one saturated, hatched colour; everything
  else is lighter or grey.
* Colour-blind-safe categorical palette (Okabe-Ito) for lines.
* Fonts embedded as Type 42 (TrueType) so camera-ready checks pass.
"""
from __future__ import annotations

import colorsys
import re
import warnings
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import collections as mcoll
from matplotlib import colors as mcolors
from matplotlib import font_manager
from matplotlib import patches as mpatches
from matplotlib import text as mtext
from matplotlib.ticker import FuncFormatter

# --------------------------------------------------------------------------
# Venue geometry (inches). Text width = full; column width = half.
# NeurIPS / ICLR are single column (5.5 in text block); "half" is a
# side-by-side subfigure. ICML is two-column (3.25 in column, 6.75 in page).
# font = default family; min_pt = smallest text allowed in print;
# sizes = (labels, legend, ticks) when base, base-1, base-2 is not right.
# Values are the usual template ones: see references/venues.md, and measure
# \textwidth in your own template when in doubt.
# --------------------------------------------------------------------------
VENUES = {
    "neurips": dict(full=5.5, half=2.7, base=9),
    "iclr": dict(full=5.5, half=2.7, base=9),
    "icml": dict(full=6.75, half=3.25, base=9),
    "cvpr": dict(full=6.875, half=3.25, base=9),
    "acl": dict(full=6.3, half=3.03, base=9),
    "aaai": dict(full=7.0, half=3.3, base=9),
    "ieee": dict(full=7.16, half=3.5, base=8),
    "acm": dict(full=7.0, half=3.33, base=8),
    "aistats": dict(full=6.75, half=3.25, base=9),
    "uai": dict(full=6.75, half=3.25, base=9),
    "eccv": dict(full=4.8, half=2.35, base=8),      # Springer LNCS, 12.2 cm
    "arxiv": dict(full=6.5, half=3.2, base=9),
    # journals allow 5-7 pt; 5 pt is the floor, not a target
    "nature": dict(full=7.2, half=3.5, base=7, font="sans", min_pt=5, sizes=(7, 6, 6)),
    "science": dict(full=7.24, half=2.24, base=7, font="sans", min_pt=5, sizes=(7, 6, 6)),
    "pnas": dict(full=7.0, half=3.42, base=8, font="sans"),
    "slide": dict(full=13.33, half=6.4, base=20, font="sans", min_pt=14),
}
_CURRENT = {"venue": "neurips"}   # last venue passed to set_style
GOLDEN = (5 ** 0.5 - 1) / 2  # 0.618

# --------------------------------------------------------------------------
# Palettes
# --------------------------------------------------------------------------
# Benchmark look (DeepSeek-style): one strong hatched blue for "ours",
# light periwinkle for our previous version, neutral greys and warm creams
# for external baselines.
BENCHMARK = ["#4E62D9", "#AEB9F7", "#B9B9B9", "#DCDCDC", "#E3CD9A", "#F4EAD3"]
# Two-condition pastel look with dark outlines (green vs salmon).
PASTEL_PAIR = ["#A9D18E", "#F2A7A3"]
PASTEL_EDGE = ["#3B6B26", "#8E3B37"]
# Okabe-Ito: colour-blind safe, good for lines.
OKABE_ITO = ["#0072B2", "#E69F00", "#009E73", "#D55E00",
             "#CC79A7", "#56B4E9", "#F0E442", "#000000"]
# Paul Tol "bright".
TOL_BRIGHT = ["#4477AA", "#EE6677", "#228833", "#CCBB44",
              "#66CCEE", "#AA3377", "#BBBBBB"]
# More Paul Tol sets (colour-blind safe), as in SciencePlots.
TOL_VIBRANT = ["#EE7733", "#0077BB", "#33BBEE", "#EE3377", "#CC3311",
               "#009988", "#BBBBBB"]
TOL_MUTED = ["#CC6677", "#332288", "#DDCC77", "#117733", "#88CCEE",
             "#882255", "#44AA99", "#999933", "#AA4499", "#DDDDDD"]
TOL_HIGH_CONTRAST = ["#004488", "#DDAA33", "#BB5566"]
# set_style(palette=...): line colour cycles. "bw" is for greyscale print
# (IEEE): dark greys, each with its own line style.
PALETTES = {
    "okabe": dict(color=OKABE_ITO), "bright": dict(color=TOL_BRIGHT),
    "vibrant": dict(color=TOL_VIBRANT), "muted": dict(color=TOL_MUTED),
    "high-contrast": dict(color=TOL_HIGH_CONTRAST),
    "bw": dict(color=["#000000", "#000000", "#555555", "#555555"],
               linestyle=["-", "--", ":", "-."]),
}
FOCAL = "#4E62D9"       # highlight colour for the proposed method
NEUTRAL = "#8C8C8C"     # reference lines, de-emphasised text
TEXT = "#222222"        # near-black text (softer than pure black)
GRID = "#E6E6E6"

SERIF = ["Times New Roman", "Times", "TeX Gyre Termes", "Nimbus Roman",
         "STIXGeneral", "DejaVu Serif"]
SANS = ["Helvetica", "Arial", "TeX Gyre Heros", "Liberation Sans",
        "DejaVu Sans"]
CM = ["Latin Modern Roman", "LM Roman 10", "CMU Serif", "cmr10",
      "DejaVu Serif"]


def set_style(venue: str = "neurips", font: Optional[str] = None,
              sizes: Optional[Sequence[float]] = None,
              usetex: bool = False, grid: bool = False,
              palette: str = "okabe") -> None:
    """Apply the paper style globally.

    venue : key of VENUES (sets default sizes)
    font  : "serif" (Times, matches NeurIPS/ICML/ICLR body), "sans", or "cm"
            (Computer Modern, matches default LaTeX / arXiv). Default: the
            venue's (sans for journals and slides, serif otherwise).
    sizes : (labels, legend+annotations, ticks) in pt. Default (9, 8, 7);
            7 pt is the smallest size that stays readable in print.
    usetex: render all text with your LaTeX install (slower, exact match).
    grid  : light horizontal grid on the value axis.
    palette: line colour cycle, a key of PALETTES ("bw" for greyscale print).
    """
    v = VENUES[venue]
    _CURRENT["venue"] = venue
    font = font or v.get("font", "serif")
    base = v["base"]
    big, mid, small = sizes or v.get("sizes") or (base, base - 1, base - 2)
    family = {"serif": SERIF, "sans": SANS, "cm": CM}[font]
    generic = "sans-serif" if font == "sans" else "serif"
    mathfont = {"serif": "stix", "sans": "dejavusans", "cm": "cm"}[font]

    plt.rcdefaults()
    mpl.rcParams.update({
        # text
        "font.family": generic,
        f"font.{generic}": family,
        "mathtext.fontset": mathfont,
        "text.usetex": usetex,
        "text.color": TEXT,
        "font.size": big,
        "axes.titlesize": big,
        "axes.labelsize": big,
        "legend.fontsize": mid,
        "legend.title_fontsize": mid,
        "xtick.labelsize": small,
        "ytick.labelsize": small,
        "axes.titlelocation": "left",
        "axes.titleweight": "regular",
        "axes.titlepad": 4,
        "axes.labelpad": 3,
        "axes.labelcolor": TEXT,
        # frame
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.6,
        "axes.edgecolor": "#333333",
        "axes.prop_cycle": mpl.cycler(**PALETTES[palette]),
        "axes.axisbelow": True,
        "axes.grid": grid,
        "axes.grid.axis": "y",
        "grid.color": GRID,
        "grid.linewidth": 0.5,
        "grid.linestyle": "-",
        # ticks
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "xtick.minor.size": 1.5,
        "ytick.minor.size": 1.5,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.minor.width": 0.4,
        "ytick.minor.width": 0.4,
        "xtick.color": "#333333",
        "ytick.color": "#333333",
        "xtick.labelcolor": TEXT,
        "ytick.labelcolor": TEXT,
        # lines and markers
        "lines.linewidth": 1.3,
        "lines.markersize": 3.5,
        "patch.linewidth": 0.6,
        "hatch.linewidth": 0.6,
        "errorbar.capsize": 2,
        # legend
        "legend.frameon": False,
        "legend.borderaxespad": 0.3,
        "legend.handlelength": 1.4,
        "legend.handletextpad": 0.5,
        "legend.columnspacing": 1.2,
        "legend.labelspacing": 0.3,
        # layout: axes fill the figure so the saved file is the real width
        "figure.constrained_layout.use": True,
        "figure.constrained_layout.h_pad": 0.02,
        "figure.constrained_layout.w_pad": 0.02,
        "figure.constrained_layout.hspace": 0.04,
        "figure.constrained_layout.wspace": 0.04,
        # output
        "figure.dpi": 150,
        "savefig.dpi": 400,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    })
    if font == "cm":                     # cmr10 has no minus glyph outside mathtext
        mpl.rcParams["axes.formatter.use_mathtext"] = True
    if usetex:
        pre = {"serif": r"\usepackage{times}\usepackage{amsmath}",
               "sans": r"\usepackage{helvet}\renewcommand{\familydefault}{\sfdefault}\usepackage{amsmath}",
               "cm": r"\usepackage{amsmath}"}[font]
        mpl.rcParams["text.latex.preamble"] = pre


def figsize(venue: str = "neurips", width="full", aspect: float = GOLDEN):
    """(w, h) in inches. width: "full", "half" or a fraction of full width.
    aspect = height / width."""
    v = VENUES[venue]
    w = v[width] if isinstance(width, str) else v["full"] * float(width)
    return (w, w * aspect)


# --------------------------------------------------------------------------
# Small utilities
# --------------------------------------------------------------------------
def lighten(color, amount: float = 0.5):
    """Mix a colour with white. amount=0 -> same, 1 -> white."""
    r, g, b = mcolors.to_rgb(color)
    return (r + (1 - r) * amount, g + (1 - g) * amount, b + (1 - b) * amount)


def desaturate(color, amount: float = 0.6):
    r, g, b = mcolors.to_rgb(color)
    h, l, s = colorsys.rgb_to_hls(r, g, b)
    return colorsys.hls_to_rgb(h, min(1, l + (1 - l) * 0.35), s * (1 - amount))


def sequential(n: int, cmap: str = "Blues", lo: float = 0.35, hi: float = 0.95):
    """n colours from light to dark: for ordered series such as compute
    budgets or model sizes (small = light, large = dark)."""
    return [plt.get_cmap(cmap)(t) for t in np.linspace(lo, hi, n)]


def bootstrap_ci(x, n: int = 10_000, alpha: float = 0.05, stat=np.mean,
                 seed: int = 0):
    """Percentile bootstrap (1 - alpha) CI of stat(x), resampling items
    (e.g. per-question correctness 0/1 on a benchmark). Returns (lo, hi)."""
    x = np.asarray(x, dtype=float)
    rng = np.random.default_rng(seed)
    s = np.concatenate([stat(x[rng.integers(0, len(x), (min(1000, n - i), len(x)))], axis=1)
                        for i in range(0, n, 1000)])   # chunks bound memory
    lo, hi = np.quantile(s, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)


def _ink(color):
    """Text colour that reads on a fill: white on dark, near-black on light."""
    r, g, b = mcolors.to_rgb(color)
    return "white" if 0.2126 * r + 0.7152 * g + 0.0722 * b < 0.45 else TEXT


def _category_axis(ax, y, names, axis="y"):
    """Category names as tick labels with no ticks and no spine."""
    if axis == "y":
        ax.set_yticks(y, names)
        ax.spines["left"].set_visible(False)
    else:
        ax.set_xticks(y, names)
        ax.spines["bottom"].set_visible(False)
    ax.tick_params(axis=axis, length=0)


def human_format(x, _pos=None):
    """1200 -> 1.2k, 3e6 -> 3M, 4.2e9 -> 4.2B."""
    for div, suf in ((1e12, "T"), (1e9, "B"), (1e6, "M"), (1e3, "k")):
        if abs(x) >= div:
            s = f"{x / div:.1f}".rstrip("0").rstrip(".")
            return s + suf
    return f"{x:g}"


def k_axis(ax, axis: str = "x"):
    """Use k/M/B tick labels (works on linear and log axes)."""
    fmt = FuncFormatter(human_format)
    (ax.xaxis if axis == "x" else ax.yaxis).set_major_formatter(fmt)


def panel_letter(ax, letter: str, dx: float = -0.16, dy: float = 1.04,
                 size: Optional[float] = None):
    """Bold (a), (b)... outside the top-left corner of the axes."""
    ax.text(dx, dy, letter, transform=ax.transAxes, fontweight="bold",
            fontsize=size or mpl.rcParams["axes.labelsize"] + 1,
            va="bottom", ha="left")


def goodness_cue(ax, text: str = "higher is better", loc: str = "upper left"):
    """Small upright ↑/↓ cue telling readers which direction is good."""
    arrow = "↓" if text.lower().startswith("lower") else "↑"
    x, ha = (0.01, "left") if "left" in loc else (0.99, "right")
    y, va = (0.99, "top") if "upper" in loc else (0.01, "bottom")
    ax.text(x, y, f"{arrow} {text}", transform=ax.transAxes, ha=ha, va=va,
            fontsize=mpl.rcParams["legend.fontsize"], color=NEUTRAL)


def save(fig, stem: str, formats: Iterable[str] = ("pdf", "png"),
         checks: bool = True) -> List[str]:
    """Save a vector PDF for LaTeX plus a PNG for slides/README.

    Then run check() and print what it finds (also Type 3 fonts in the PDF).
    Returns the list of problems: empty means ready for the paper.
    """
    # no timestamps: re-rendering an unchanged figure gives the same bytes
    meta = {"pdf": {"CreationDate": None}, "svg": {"Date": None}}
    for f in formats:
        fig.savefig(f"{stem}.{f}", metadata=meta.get(f))
    if not checks:
        return []
    issues = check(fig)
    if "pdf" in formats and b"/Subtype /Type3" in Path(f"{stem}.pdf").read_bytes():
        issues.append("PDF has Type 3 fonts (camera-ready checks reject them): "
                      "set rcParams['pdf.fonttype'] = 42")
    if issues:
        print(f"paperplots: {stem}: {len(issues)} problem(s)")
        for i in issues:
            print("  -", i)
    return issues


# --------------------------------------------------------------------------
# Checks: what reviewers and camera-ready tools catch, caught first.
# --------------------------------------------------------------------------
def _short(t) -> str:
    s = t.get_text().replace("\n", " ").strip()
    return repr(s if len(s) <= 28 else s[:25] + "...")


def _drawn_texts(fig):
    """Visible, non-empty Text artists that will actually be drawn
    (tick labels outside the view limits are skipped)."""
    hidden = set()
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            lo, hi = sorted(axis.get_view_interval())
            eps = 1e-9 * (hi - lo or 1)
            for tick in axis.get_major_ticks() + axis.get_minor_ticks():
                if not lo - eps <= tick.get_loc() <= hi + eps:
                    hidden.update((id(tick.label1), id(tick.label2)))
    out = []
    for t in fig.findobj(mtext.Text):
        if id(t) in hidden or not t.get_text().strip():
            continue
        if t.get_visible() and (t.axes is None or t.axes.get_visible()):
            out.append(t)
    return out


def _hits_data(ax, box, include_bars=False) -> bool:
    for ln in ax.lines:
        if not ln.get_visible() or len(ln.get_xdata()) == 0:
            continue
        path = ln.get_transform().transform_path(ln.get_path())
        if ln.get_linestyle() not in ("None", "", " ") and len(path.vertices) > 1:
            if path.intersects_bbox(box, filled=False):
                return True
        if ln.get_marker() not in (None, "None", "", " "):
            if box.count_contains(path.vertices):
                return True
    for col in ax.collections:
        if isinstance(col, mcoll.PathCollection) and col.get_visible():
            pts = col.get_offset_transform().transform(col.get_offsets())
            if len(pts) and box.count_contains(pts):
                return True
    if include_bars:
        for p in ax.patches:
            if isinstance(p, mpatches.Rectangle) and p.get_visible() and \
                    p.get_window_extent().overlaps(box):
                return True
    return False


def check(fig, min_pt: Optional[float] = None) -> List[str]:
    """List the problems in a figure as it will be saved. Empty list = clean.

    Flags: text overlapping text; text below the venue's minimum size (at
    the size it will print); a saved page wider or narrower than designed
    (LaTeX would rescale every font); annotations or legends sitting on
    lines, points or bars; fonts silently replaced by a fallback; characters
    the font has no glyph for (drawn as empty boxes).
    """
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fig.draw_without_rendering()
    r = fig.canvas.get_renderer()
    px = fig.dpi / 72                          # pixels per point
    min_pt = min_pt or VENUES[_CURRENT["venue"]].get("min_pt", 6)
    issues = []

    # 1. width as saved vs as designed
    w = fig.get_figwidth()
    saved = w
    if mpl.rcParams["savefig.bbox"] == "tight":
        saved = fig.get_tightbbox(r).width + 2 * mpl.rcParams["savefig.pad_inches"]
    scale = w / saved
    if abs(scale - 1) > 0.03:
        what = "wide" if saved > w else "narrow"
        issues.append(
            f"saved PDF is {saved:.2f} in {what}, designed for {w:.2f} in: "
            + ("something sticks out past the figure (legend, label, "
               "annotation); move it inside. " if saved > w else
               "the figure has empty margins. ")
            + f"Placed at its design width, all text scales by {scale:.2f}.")

    texts = _drawn_texts(fig)
    # Text's own box: for annotations this leaves out the arrow, which is
    # meant to touch the point it labels and may cross other series.
    boxes = [mtext.Text.get_window_extent(t, r) for t in texts]
    box_of = dict(zip(map(id, texts), boxes))

    # 2. size at print
    small = sorted({round(t.get_fontsize() * min(scale, 1), 1) for t in texts
                    if t.get_fontsize() * min(scale, 1) < min_pt - 0.05})
    for size in small:
        who = [_short(t) for t in texts
               if round(t.get_fontsize() * min(scale, 1), 1) == size][:3]
        issues.append(f"text prints at {size} pt, below the {min_pt:g} pt "
                      f"minimum: {', '.join(who)}")

    # 3. text on text
    pad = 0.5 * px
    shrunk = [b.expanded(1, 1).padded(-pad) for b in boxes]
    for i in range(len(texts)):
        for j in range(i + 1, len(texts)):
            if shrunk[i].width > 0 and shrunk[j].width > 0 and \
                    shrunk[i].overlaps(shrunk[j]):
                issues.append(f"text overlap: {_short(texts[i])} and "
                              f"{_short(texts[j])}")

    # 4. annotations and legends on data
    for ax in fig.axes:
        for t in ax.texts:
            if id(t) in box_of and _hits_data(ax, box_of[id(t)].padded(-pad)):
                issues.append(f"text {_short(t)} sits on data: move it off "
                              "the lines/points (xytext offset or another spot)")
        leg = ax.get_legend()
        if leg is not None and leg.get_visible() and \
                _hits_data(ax, leg.get_window_extent(r).padded(-pad), True):
            issues.append("legend covers data: move it (loc=...) or put it "
                          "above the axes / label lines directly")

    # 5. fonts that fell back to matplotlib's DejaVu
    seen = set()
    for t in texts:
        fp = t.get_fontproperties()
        fam = fp.get_family()[0]
        wanted = mpl.rcParams.get(f"font.{fam}", [fam]) if fam in (
            "serif", "sans-serif", "monospace") else [fam]
        real = [n for n in wanted if "dejavu" not in n.lower()]
        got = font_manager.FontProperties(
            fname=font_manager.findfont(fp)).get_name()
        if real and got.lower() not in {n.lower() for n in real} \
                and (real[0], got) not in seen:
            seen.add((real[0], got))
            issues.append(f"font {real[0]!r} not found, text uses {got!r}: "
                          "install it or pick another font in set_style")

    # 6. characters the font cannot draw
    missing = sorted({m.group(1) for w in caught
                      for m in [re.search(r"Glyph \d+ \((.+?)\) missing", str(w.message))] if m})
    if missing:
        issues.append(f"missing glyph(s) {', '.join(missing)}: the font draws an empty "
                      "box; use words or mathtext ($\\checkmark$ needs usetex) instead")
    return issues


# --------------------------------------------------------------------------
# Plot helpers
# --------------------------------------------------------------------------
def grouped_bars(ax, groups: Sequence[str], series: Dict[str, Sequence[float]],
                 colors: Optional[Sequence] = None, focal: Optional[str] = None,
                 hatch: str = "////", sublabels: Optional[Sequence[str]] = None,
                 annotate: str = "all", value_fmt: str = "{:.1f}",
                 rotate_values: bool = False, bold_best: bool = True,
                 group_width: float = 0.82, edgecolor: Optional[str] = None,
                 hatch_all: bool = False, baseline: float = 0.0):
    """Benchmark-style grouped bar chart.

    series     : {name: values per group}; the dict order is the bar order.
    focal      : name of the proposed method: drawn hatched.
    bold_best  : bold the best value in each group (ties all bold), whoever
                 it belongs to. The focal method is never bolded when it loses.
    sublabels  : small italic metric under each group name, e.g. "(Pass@1)".
    annotate   : "all", "focal", "best" or "none" for value labels on bars.
    rotate_values : vertical value labels (use when bars are narrow).
    hatch_all  : hatch every bar (the two-condition pastel look).
    baseline   : value bars grow from (e.g. 50 for win rate vs a reference),
                 so bars below the reference point downward.
    """
    names = list(series)
    k = len(names)
    colors = list(colors) if colors is not None else BENCHMARK[:k]
    x = np.arange(len(groups))
    bw = group_width / k
    vals = np.array([series[n] for n in names], dtype=float)
    with np.errstate(invalid="ignore"):
        is_best = np.isclose(vals, np.nanmax(vals, axis=0))
    fs = mpl.rcParams["xtick.labelsize"]
    bars = {}
    for i, n in enumerate(names):
        is_focal = n == focal
        h = hatch if (is_focal or hatch_all) else None
        ec = edgecolor if edgecolor else ("white" if h and not hatch_all else "none")
        b = ax.bar(x + (i - (k - 1) / 2) * bw, vals[i] - baseline, bw * 0.96,
                   bottom=baseline,
                   color=colors[i], label=n, hatch=h, edgecolor=ec,
                   linewidth=0.6 if edgecolor else 0, zorder=2)
        bars[n] = b
        for j, rect in enumerate(b):
            show = (annotate == "all" or (annotate == "focal" and is_focal)
                    or (annotate == "best" and is_best[i, j]))
            if not show or np.isnan(vals[i, j]):
                continue
            weight = "bold" if (bold_best and is_best[i, j]) else "normal"
            up = vals[i, j] >= baseline
            ax.annotate(value_fmt.format(vals[i, j]),
                        (rect.get_x() + rect.get_width() / 2, vals[i, j]),
                        xytext=(0, 1.5 if up else -1.5), textcoords="offset points",
                        ha="center", va="bottom" if up else "top", fontsize=fs,
                        fontweight=weight, rotation=90 if rotate_values else 0,
                        color=TEXT)
    ax.set_xticks(x)
    if sublabels:
        ax.set_xticklabels(groups, fontweight="bold",
                           fontsize=mpl.rcParams["axes.labelsize"])
        for xi, s in zip(x, sublabels):
            ax.annotate(s, (xi, 0), xycoords=("data", "axes fraction"),
                        xytext=(0, -4 - mpl.rcParams["axes.labelsize"] * 1.3),
                        textcoords="offset points", ha="center", va="top",
                        fontsize=fs, style="italic", color="#555555")
    else:
        ax.set_xticklabels(groups)
    ax.tick_params(axis="x", length=0)
    ax.set_xlim(-0.5, len(groups) - 0.5)
    return bars


def reference_line(ax, y: float, label: str, color: str = "#A33A3A",
                   ls=(0, (5, 3)), lw: float = 1.6):
    """Horizontal dashed reference (human level, chance, previous SOTA)."""
    return ax.axhline(y, color=color, ls=ls, lw=lw, label=label, zorder=1.5)


def line_with_band(ax, x, runs, label: str, color, band: str = "std",
                   lw: float = 1.4, alpha: float = 0.18, focal: bool = False,
                   **kw):
    """Mean curve over seeds with a shaded band.

    runs : array (n_seeds, len(x)). band: "std", "sem" or "minmax".
    """
    runs = np.asarray(runs, dtype=float)
    m = np.nanmean(runs, axis=0)
    if band == "minmax":
        lo, hi = np.nanmin(runs, 0), np.nanmax(runs, 0)
    else:
        s = np.nanstd(runs, axis=0, ddof=1)
        if band == "sem":
            s = s / np.sqrt(runs.shape[0])
        lo, hi = m - s, m + s
    ax.fill_between(x, lo, hi, color=color, alpha=alpha, lw=0, zorder=2)
    (ln,) = ax.plot(x, m, color=color, lw=lw * (1.35 if focal else 1),
                    label=label, zorder=3 if focal else 2.5, **kw)
    return ln


def label_line_ends(ax, lines, labels=None, dx: float = 4, min_gap_pt=None):
    """Put each series' name at the right end of its line (no legend box).
    Labels are nudged apart vertically so they never overlap.
    Call it last, after limits and scales are set: it lays the figure out
    once to measure where the line ends really are."""
    labels = labels or [l.get_label() for l in lines]
    fs = mpl.rcParams["legend.fontsize"]
    gap = min_gap_pt or fs * 1.15
    ax.figure.draw_without_rendering()       # final limits and layout
    to_pt = 72 / ax.figure.dpi
    ends = [(np.asarray(ln.get_xdata())[-1], np.asarray(ln.get_ydata())[-1])
            for ln in lines]
    y_pt = [ax.transData.transform(e)[1] * to_pt for e in ends]
    order = np.argsort(y_pt)
    ys = [y_pt[i] for i in order]
    for a in range(1, len(ys)):              # push upward to keep a gap
        ys[a] = max(ys[a], ys[a - 1] + gap)
    for i, y in zip(order, ys):
        # anchored to the data point, so later layout changes keep it there
        ax.annotate(labels[i], ends[i], xytext=(dx, y - y_pt[i]),
                    textcoords="offset points", va="center", ha="left",
                    color=lines[i].get_color(), fontsize=fs,
                    annotation_clip=False)


def identity_scatter(ax, x, y, text: Optional[str] = None, color=TEXT,
                     s: float = 4, lim=None):
    """Scatter with a y = x line: for conservation / calibration checks."""
    ax.scatter(x, y, s=s, color=color, lw=0, zorder=3)
    lim = lim or (min(np.min(x), np.min(y)), max(np.max(x), np.max(y)))
    pad = 0.15 * (lim[1] - lim[0])
    ref = np.array([lim[0] - pad, lim[1] + pad])
    ax.plot(ref, ref, color=NEUTRAL, lw=0.8, zorder=1)
    if text:
        ax.text(0.04, 0.96, text, transform=ax.transAxes, ha="left", va="top",
                fontsize=mpl.rcParams["legend.fontsize"])


def ramp_hist(ax, data, bins, cmap: str = "Reds", log: bool = True,
              vmin_frac: float = 0.12, edgecolor: str = "#3A0F0F"):
    """Histogram whose bars are shaded by their x value (Fig. 6 look)."""
    counts, edges = np.histogram(data, bins=bins)
    centers = (edges[:-1] + edges[1:]) / 2
    cm = plt.get_cmap(cmap)
    lo, hi = edges[0], edges[-1]
    t = vmin_frac + (1 - vmin_frac) * (centers - lo) / (hi - lo)
    ax.bar(centers, counts, width=np.diff(edges) * 0.92,
           color=cm(np.clip(t, 0, 1)), edgecolor=edgecolor, lw=0.4, zorder=2)
    if log:
        ax.set_yscale("log")
    return counts, edges


def annotated_heatmap(ax, M, rows, cols, cmap: str = "RdBu",
                      center: Optional[float] = 0.0,
                      fmt: str = "{:+.1f}", cbar_label: Optional[str] = None,
                      vlim: Optional[float] = None, bold_mask=None):
    """Heatmap with the value printed in every cell.

    center : diverging colours around this value (e.g. 0 for deltas vs the
             full model). None = sequential colours from min to max: use it
             when all values share a sign, so no half of the map is wasted.
    """
    M = np.asarray(M, dtype=float)
    if center is None:
        norm = mcolors.Normalize(vmin=np.nanmin(M), vmax=np.nanmax(M))
    else:
        vlim = vlim or np.nanmax(np.abs(M - center)) or 1.0
        norm = mcolors.TwoSlopeNorm(vcenter=center, vmin=center - vlim,
                                    vmax=center + vlim)
    im = ax.imshow(M, cmap=cmap, norm=norm, aspect="auto")
    cm = plt.get_cmap(cmap)
    fs = mpl.rcParams["xtick.labelsize"]
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            r, g, b, _ = cm(norm(M[i, j]))
            lum = 0.2126 * r + 0.7152 * g + 0.0722 * b
            w = "bold" if (bold_mask is not None and bold_mask[i, j]) else "normal"
            ax.text(j, i, fmt.format(M[i, j]).replace("-", "\u2212"),  # true minus
                    ha="center", va="center",
                    fontsize=fs, fontweight=w,
                    color="white" if lum < 0.45 else TEXT)
    ax.set_xticks(range(len(cols)), cols)
    ax.set_yticks(range(len(rows)), rows)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = ax.figure.colorbar(im, ax=ax, fraction=0.05, pad=0.03)
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=2, width=0.5)
    if center is not None:
        cb.set_ticks([center - vlim, center, center + vlim])
    if cbar_label:
        cb.set_label(cbar_label)
    return im, cb


def pareto_front(x, y, minimize_x: bool = True, maximize_y: bool = True):
    """Indices of Pareto-optimal points, sorted by x."""
    x, y = np.asarray(x), np.asarray(y)
    order = np.argsort(x if minimize_x else -x)
    front, best = [], -np.inf
    for i in order:
        v = y[i] if maximize_y else -y[i]
        if v > best:
            front.append(i)
            best = v
    return front


def win_tie_loss(ax, opponents: Sequence[str], win, tie, loss,
                 colors=(FOCAL, "#D9D9D9", "#E8A48C"),
                 labels=("Win", "Tie", "Loss"), min_label: float = 8,
                 header: bool = True):
    """Head-to-head results as 100 % stacked horizontal bars, one row per
    opponent, first opponent on top. win/tie/loss in percent. Segments of at
    least min_label % get their value written inside.
    header : write Win / Tie / Loss above the top row instead of needing a
             legend (bars keep their labels, so ax.legend() still works)."""
    y = np.arange(len(opponents))[::-1]
    left = np.zeros(len(opponents))
    fs = mpl.rcParams["xtick.labelsize"]
    for vals, c, lab in zip((win, tie, loss), colors, labels):
        vals = np.asarray(vals, dtype=float)
        ax.barh(y, vals, left=left, height=0.62, color=c, label=lab,
                edgecolor="white", linewidth=0.6, zorder=2)
        for yi, l, v in zip(y, left, vals):
            if v >= min_label:
                ax.text(l + v / 2, yi, f"{v:.0f}%", ha="center", va="center",
                        fontsize=fs, color=_ink(c))
        if header:
            ax.annotate(lab, (left[0] + vals[0] / 2, y[0] + 0.31), xytext=(0, 2),
                        textcoords="offset points", ha="center", va="bottom",
                        fontsize=mpl.rcParams["legend.fontsize"], color=TEXT)
        left += vals
    _category_axis(ax, y[::-1], list(opponents)[::-1])
    ax.set_ylim(-0.45, len(opponents) - 0.1)
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 25, 50, 75, 100])


def dot_ci(ax, names: Sequence[str], mean, lo, hi, focal=None,
           higher_better: bool = True, sort: bool = True,
           ref: Optional[float] = None, color: str = "#555555"):
    """Ranking or forest plot: a dot at each estimate with a horizontal
    whisker for its interval, best on top.

    focal : name (or list of names) drawn in FOCAL with a bold label.
    ref   : vertical reference line, e.g. 0 for differences, 1 for ratios.
    Use instead of bars when zero is not meaningful or intervals matter.
    """
    mean, lo, hi = (np.asarray(a, dtype=float) for a in (mean, lo, hi))
    focal = {focal} if isinstance(focal, str) else set(focal or ())
    order = np.argsort(mean if higher_better else -mean) if sort else \
        np.arange(len(names))[::-1]
    if ref is not None:
        ax.axvline(ref, color=NEUTRAL, lw=0.8, ls=(0, (3, 2)), zorder=1)
    for yi, i in enumerate(order):
        c = FOCAL if names[i] in focal else color
        ax.plot([lo[i], hi[i]], [yi, yi], color=c, lw=1.0, zorder=2,
                solid_capstyle="butt")
        ax.plot(mean[i], yi, "o", color=c, ms=4, zorder=3)
    _category_axis(ax, np.arange(len(order)), [names[i] for i in order])
    for t in ax.get_yticklabels():
        if t.get_text() in focal:
            t.set_color(FOCAL)
            t.set_fontweight("bold")
    ax.set_ylim(-0.6, len(order) - 0.4)
    ax.grid(axis="x", color=GRID, lw=0.5)


def delta_bars(ax, names: Sequence[str], delta, pos_color=FOCAL,
               neg_color="#B9B9B9", value_fmt: str = "{:+.1f}",
               sort: bool = True):
    """Per-task change vs a baseline as horizontal bars, largest gain on
    top: gains in pos_color, losses in neg_color, a zero line, and the value
    at each bar's end."""
    delta = np.asarray(delta, dtype=float)
    order = np.argsort(delta) if sort else np.arange(len(names))[::-1]
    d = delta[order]
    y = np.arange(len(d))
    ax.barh(y, d, height=0.68, zorder=2,
            color=[pos_color if v >= 0 else neg_color for v in d])
    ax.axvline(0, color="#333333", lw=0.6, zorder=3)
    fs = mpl.rcParams["xtick.labelsize"]
    for yi, v in zip(y, d):
        ax.annotate(value_fmt.format(v).replace("-", "\u2212"), (v, yi),  # true minus
                    xytext=(2 if v >= 0 else -2, 0),
                    textcoords="offset points", ha="left" if v >= 0 else "right",
                    va="center", fontsize=fs)
    _category_axis(ax, y, [names[i] for i in order])
    ax.margins(x=0.14)


def dumbbell(ax, names: Sequence[str], before, after,
             labels=("Before", "After"), colors=("#B9B9B9", FOCAL),
             sort: bool = True):
    """Paired change per item: a grey dot (before) joined to a coloured dot
    (after), sorted so the largest change is on top."""
    before, after = np.asarray(before, dtype=float), np.asarray(after, dtype=float)
    order = np.argsort(after - before) if sort else np.arange(len(names))[::-1]
    y = np.arange(len(order))
    ax.hlines(y, before[order], after[order], color="#CFCFCF", lw=1.6, zorder=1)
    ax.scatter(before[order], y, s=18, color=colors[0], lw=0, zorder=2,
               label=labels[0])
    ax.scatter(after[order], y, s=18, color=colors[1], lw=0, zorder=3,
               label=labels[1])
    _category_axis(ax, y, [names[i] for i in order])
    ax.set_ylim(-0.6, len(order) - 0.4)
    ax.grid(axis="x", color=GRID, lw=0.5)


def reliability_diagram(ax, confidence, correct, n_bins: int = 10,
                        color=FOCAL, show_gap: bool = True) -> float:
    """Calibration plot: accuracy per confidence bin as bars against the
    y = x diagonal, the gap to it hatched, and ECE in the corner. Readers
    expect a square plot: give it a square slot or ax.set_aspect("equal").
    Returns the expected calibration error (fraction, not %)."""
    conf = np.asarray(confidence, dtype=float)
    corr = np.asarray(correct, dtype=float)
    b = np.minimum((conf * n_bins).astype(int), n_bins - 1)
    counts = np.bincount(b, minlength=n_bins)
    has = counts > 0
    acc = np.bincount(b, corr, n_bins)[has] / counts[has]
    avg = np.bincount(b, conf, n_bins)[has] / counts[has]
    ece = float(np.sum(counts[has] / conf.size * np.abs(acc - avg)))
    w = 1 / n_bins
    x = (np.arange(n_bins)[has] + 0.5) * w
    ax.bar(x, acc, width=w * 0.92, color=color, label="Accuracy", zorder=2)
    if show_gap:
        ax.bar(x, avg - acc, bottom=acc, width=w * 0.92, color="none",
               edgecolor="#B04A3F", hatch="////", lw=0.6, label="Gap", zorder=2.5)
    ax.plot([0, 1], [0, 1], color=NEUTRAL, lw=0.8, ls=(0, (3, 2)), zorder=3,
            label="Perfect calibration")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.text(0.04, 0.96, f"ECE = {100 * ece:.1f}%", transform=ax.transAxes,
            ha="left", va="top", fontsize=mpl.rcParams["legend.fontsize"])
    return ece


def raincloud(ax, data: Sequence, labels: Sequence[str], colors=None,
              focal: Optional[str] = None, jitter: float = 0.07,
              point_size: float = 3, seed: int = 0):
    """Distribution per group: half violin (shape), a narrow box (median and
    IQR, no whiskers) and every raw point jittered beside it. Prefer it to a
    bare box or bar with error bars whenever the points can be shown."""
    rng = np.random.default_rng(seed)
    if colors is None:
        colors = [FOCAL if l == focal else "#8C8C8C" for l in labels] if focal \
            else OKABE_ITO[:len(labels)]
    for i, (d, c) in enumerate(zip(data, colors)):
        d = np.asarray(d, dtype=float)
        body = ax.violinplot([d], positions=[i], widths=0.7,
                             showextrema=False)["bodies"][0]
        v = body.get_paths()[0].vertices
        v[:, 0] = np.minimum(v[:, 0], i)           # keep the left half
        body.set_facecolor(c)
        body.set_edgecolor("none")
        body.set_alpha(0.35)
        q1, med, q3 = np.percentile(d, [25, 50, 75])
        ax.add_patch(mpatches.Rectangle((i - 0.03, q1), 0.06, q3 - q1,
                                        facecolor="white", edgecolor="#333333",
                                        lw=0.6, zorder=3))
        ax.plot([i - 0.03, i + 0.03], [med, med], color="#333333", lw=1.0,
                zorder=4)
        ax.scatter(i + 0.15 + rng.uniform(-jitter, jitter, d.size), d,
                   s=point_size, color=c, alpha=0.6, lw=0, zorder=2,
                   rasterized=d.size > 500)
    _category_axis(ax, np.arange(len(labels)), labels, axis="x")
    ax.spines["bottom"].set_visible(True)
    ax.set_xlim(-0.55, len(labels) - 0.45)
    for t in ax.get_xticklabels():
        if t.get_text() == focal:
            t.set_fontweight("bold")


def sig_bracket(ax, x1: float, x2: float, y: float, text: str,
                h: Optional[float] = None, color=TEXT):
    """Bracket from group x1 to x2 at height y with a label above it, such
    as "p < 0.01" or "n.s.". Name the test in the caption.
    h : height of the bracket's legs in data units (default 2 % of y-range)."""
    lo, hi = ax.get_ylim()
    h = h or 0.02 * (hi - lo)
    ax.plot([x1, x1, x2, x2], [y, y + h, y + h, y], color=color, lw=0.7,
            zorder=4)
    ax.annotate(text, ((x1 + x2) / 2, y + h), xytext=(0, 1),
                textcoords="offset points", ha="center", va="bottom",
                fontsize=mpl.rcParams["legend.fontsize"], color=color)


# --------------------------------------------------------------------------
# LaTeX tables (booktabs): bold best, underline second, grey ± std
# --------------------------------------------------------------------------
def booktabs_table(rows: Sequence[str], cols: Sequence[str], mean, std=None,
                   higher_better: Sequence[bool] = None, fmt: str = "{:.1f}",
                   highlight_row: Optional[str] = None, caption: str = "",
                   label: str = "tab:results", groups=None,
                   cell_cmap: Optional[str] = None) -> str:
    """Return a complete LaTeX table string.

    Needs in your preamble: \\usepackage{booktabs,xcolor,colortbl}
    groups : optional list of (title, n_cols) for a spanning header row.
    highlight_row : row name to shade (usually "Ours").
    NaN in mean prints as "--". Ties share bold / underline.
    cell_cmap : e.g. "Blues": shade each cell by its value within its column
            (darker = better). Needs \\usepackage[table]{xcolor}.
    """
    mean = np.asarray(mean, dtype=float)
    std = None if std is None else np.asarray(std, dtype=float)
    nc = mean.shape[1]
    hb = higher_better if higher_better is not None else [True] * nc
    rank = _ranks(mean, hb)
    arrows = [r"$\uparrow$" if h else r"$\downarrow$" for h in hb]
    out = [r"\begin{table}[t]", r"\centering", r"\small"]
    if caption:
        out.append(rf"\caption{{{caption}}}\label{{{label}}}")
    out.append(r"\begin{tabular}{l" + "c" * nc + "}")
    out.append(r"\toprule")
    if groups:
        cells, start = [""], 2
        rules = []
        for title, n in groups:
            cells.append(rf"\multicolumn{{{n}}}{{c}}{{{title}}}")
            rules.append(rf"\cmidrule(lr){{{start}-{start + n - 1}}}")
            start += n
        out.append(" & ".join(cells) + r" \\")
        out.append(" ".join(rules))
    out.append("Method & " + " & ".join(f"{c} {a}" for c, a in zip(cols, arrows)) + r" \\")
    out.append(r"\midrule")
    for i, r in enumerate(rows):
        cells = []
        for j in range(nc):
            if np.isnan(mean[i, j]):
                cells.append("--")
                continue
            s = fmt.format(mean[i, j])
            if rank[i, j] == 1:
                s = rf"\textbf{{{s}}}"
            elif rank[i, j] == 2:
                s = rf"\underline{{{s}}}"
            if std is not None:
                s += rf"{{\scriptsize\color{{gray}}$\pm${fmt.format(std[i, j])}}}"
            if cell_cmap:
                s = _cell_colour(mean[:, j], i, hb[j], cell_cmap) + s
            cells.append(s)
        prefix = r"\rowcolor{blue!6} " if r == highlight_row else ""
        name = rf"\textbf{{{r}}}" if r == highlight_row else r
        if r == highlight_row and i > 0:
            out.append(r"\midrule")
        out.append(prefix + name + " & " + " & ".join(cells) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(out)


def _ranks(mean, hb):
    """1 = best, 2 = second per column; ties share a rank; NaN unranked."""
    rank = np.zeros_like(mean, dtype=int)
    for j in range(mean.shape[1]):
        col = mean[:, j] if hb[j] else -mean[:, j]
        distinct = np.unique(col[~np.isnan(col)])[::-1]
        for r, v in enumerate(distinct[:2], start=1):
            rank[col == v, j] = r
    return rank


def _cell_colour(col, i, higher_better, cmap):
    lo, hi = np.nanmin(col), np.nanmax(col)
    t = 0.5 if hi == lo else (col[i] - lo) / (hi - lo)
    t = t if higher_better else 1 - t
    rgb = plt.get_cmap(cmap)(0.05 + 0.45 * t)       # light half: text stays dark
    return rf"\cellcolor[HTML]{{{mcolors.to_hex(rgb)[1:].upper()}}}"


def ablation_table(components: Sequence[str], on, cols: Sequence[str], scores,
                   higher_better: Sequence[bool] = None, fmt: str = "{:.1f}",
                   caption: str = "", label: str = "tab:ablation") -> str:
    """LaTeX ablation table: one check-mark column per component, then the
    scores; best per score column bold, second underlined.

    on : (rows, len(components)) truthy = component used in that row.
    Needs \\usepackage{booktabs,amssymb}.
    """
    on = np.asarray(on, dtype=bool)
    scores = np.asarray(scores, dtype=float)
    hb = higher_better if higher_better is not None else [True] * len(cols)
    rank = _ranks(scores, hb)
    arrows = [r"$\uparrow$" if h else r"$\downarrow$" for h in hb]
    out = [r"\begin{table}[t]", r"\centering", r"\small"]
    if caption:
        out.append(rf"\caption{{{caption}}}\label{{{label}}}")
    out += [r"\begin{tabular}{" + "c" * len(components) + "|" + "c" * len(cols) + "}",
            r"\toprule",
            " & ".join(list(components) + [f"{c} {a}" for c, a in zip(cols, arrows)]) + r" \\",
            r"\midrule"]
    for i in range(len(on)):
        marks = [r"$\checkmark$" if m else "" for m in on[i]]
        vals = []
        for j in range(len(cols)):
            v = fmt.format(scores[i, j])
            vals.append(rf"\textbf{{{v}}}" if rank[i, j] == 1 else
                        rf"\underline{{{v}}}" if rank[i, j] == 2 else v)
        out.append(" & ".join(marks + vals) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(out)


def sparkline(values, stem, width: float = 0.55, height: float = 0.14,
              color=TEXT, mark: str = "last") -> str:
    """Save a tiny line (no axes) as <stem>.pdf for a table cell and return
    the LaTeX to include it at text height. mark: "last", "max" or "none"."""
    y = np.asarray(values, dtype=float)
    fig = plt.figure(figsize=(width, height), layout="none")
    ax = fig.add_axes([0.03, 0.12, 0.94, 0.76])
    ax.plot(y, color=color, lw=0.6)
    if mark != "none":
        i = len(y) - 1 if mark == "last" else int(np.nanargmax(y))
        ax.plot(i, y[i], "o", ms=1.3, color=FOCAL)
    ax.axis("off")
    ax.margins(0.04, 0.15)
    fig.savefig(f"{stem}.pdf", bbox_inches=None, pad_inches=0,
                metadata={"CreationDate": None})
    plt.close(fig)
    return rf"\includegraphics[height=1.6ex]{{{Path(stem).name}.pdf}}"


# --------------------------------------------------------------------------
# Estimators: the numbers behind ROC/PR, pass@k, survival, rank and scaling
# plots. Pure numpy; scipy not needed.
# --------------------------------------------------------------------------
def roc_curve(y, score):
    """(fpr, tpr, auc) for binary labels y (1 = positive). Ties in score are
    one step (count half), as in scikit-learn."""
    y, score = np.asarray(y, bool), np.asarray(score, float)
    order = np.argsort(-score, kind="mergesort")
    y, score = y[order], score[order]
    last = np.r_[np.flatnonzero(np.diff(score)), len(y) - 1]   # end of each tie run
    tp = np.cumsum(y)[last]
    fp = (last + 1) - tp
    tpr = np.r_[0, tp / max(y.sum(), 1)]
    fpr = np.r_[0, fp / max((~y).sum(), 1)]
    return fpr, tpr, float(np.sum(np.diff(fpr) * (tpr[1:] + tpr[:-1]) / 2))


def pr_curve(y, score):
    """(recall, precision, average_precision); AP = sum of precision x
    recall step, as in scikit-learn (no interpolation)."""
    y, score = np.asarray(y, bool), np.asarray(score, float)
    order = np.argsort(-score, kind="mergesort")
    y, score = y[order], score[order]
    last = np.r_[np.flatnonzero(np.diff(score)), len(y) - 1]
    tp = np.cumsum(y)[last]
    prec = tp / (last + 1)
    rec = tp / max(y.sum(), 1)
    ap = float(np.sum(np.diff(np.r_[0, rec]) * prec))
    return np.r_[0, rec], np.r_[1, prec], ap


def pass_at_k(n: int, c: int, k):
    """Unbiased pass@k (Chen et al. 2021): chance that at least one of k
    samples drawn from n generations (c correct) is correct. k may be an array."""
    k = np.asarray(k)
    out = np.array([1.0 if n - c < kk else
                    1 - np.prod(1 - kk / np.arange(n - c + 1, n + 1))
                    for kk in np.atleast_1d(k)])
    return out if k.ndim else float(out[0])


def kaplan_meier(time, event, alpha: float = 0.05):
    """Survival curve: (t, S, lo, hi) at 0 and each event time; plot with
    ax.step(t, S, where="post"). event: 1 = event seen, 0 = censored.
    CI: Greenwood variance on the log(-log S) scale (stays in [0, 1])."""
    from statistics import NormalDist
    time, event = np.asarray(time, float), np.asarray(event, bool)
    z = NormalDist().inv_cdf(1 - alpha / 2)
    t_out, s_out, lo, hi = [0.0], [1.0], [1.0], [1.0]
    s, gw = 1.0, 0.0
    for t in np.unique(time[event]):
        n = np.sum(time >= t)
        d = np.sum((time == t) & event)
        s *= 1 - d / n
        gw += d / (n * (n - d)) if n > d else np.inf
        if 0 < s < 1 and np.isfinite(gw):
            se = np.sqrt(gw) / abs(np.log(s))
            a, b = s ** np.exp(z * se), s ** np.exp(-z * se)
        else:
            a = b = s
        t_out.append(t); s_out.append(s); lo.append(a); hi.append(b)
    return tuple(np.array(v) for v in (t_out, s_out, lo, hi))


_NEMENYI_Q = {0.05: [1.960, 2.343, 2.569, 2.728, 2.850, 2.949, 3.031, 3.102, 3.164],
              0.10: [1.645, 2.052, 2.291, 2.459, 2.589, 2.693, 2.780, 2.855, 2.920]}


def critical_difference(scores, alpha: float = 0.05, higher_better: bool = True):
    """Average rank per method (1 = best) over datasets and the Nemenyi
    critical difference (Demsar 2006). scores: (datasets, methods), 2-10
    methods. Methods whose ranks differ by less than cd are not
    significantly different."""
    sc = np.asarray(scores, float)
    sc = -sc if higher_better else sc
    ranks = np.zeros_like(sc)
    for i, row in enumerate(sc):
        order = np.argsort(row, kind="mergesort")
        r = np.empty(len(row))
        r[order] = np.arange(1, len(row) + 1)
        for v in np.unique(row):              # ties: mean rank
            r[row == v] = r[row == v].mean()
        ranks[i] = r
    n, k = sc.shape
    cd = _NEMENYI_Q[alpha][k - 2] * np.sqrt(k * (k + 1) / (6 * n))
    return ranks.mean(0), float(cd)


def performance_profile(costs, taus):
    """Dolan-More profile. costs: (problems, solvers), lower is better,
    np.inf = failed. Returns rho (solvers, len(taus)): fraction of problems
    each solver solves within tau x the best solver's cost."""
    c = np.asarray(costs, float)
    ratio = c / np.min(c, axis=1, keepdims=True)
    return np.array([[np.mean(ratio[:, s] <= t) for t in taus]
                     for s in range(c.shape[1])])


def power_law_fit(x, y):
    """Least squares in log-log: y = a * x**b. Returns (a, b)."""
    b, loga = np.polyfit(np.log(x), np.log(y), 1)
    return float(np.exp(loga)), float(b)


def kde(x, grid, bw: Optional[float] = None):
    """Gaussian kernel density of x on grid (Scott's rule unless bw)."""
    x = np.asarray(x, float)
    bw = bw or 1.06 * x.std(ddof=1) * len(x) ** -0.2
    z = (np.asarray(grid)[:, None] - x[None]) / bw
    return np.exp(-0.5 * z ** 2).sum(1) / (len(x) * bw * np.sqrt(2 * np.pi))


def qq_points(x):
    """(theoretical normal quantiles, sorted standardized sample) for a
    normal Q-Q plot; plot against the y = x line."""
    from statistics import NormalDist
    x = np.sort(np.asarray(x, float))
    n = len(x)
    p = (np.arange(1, n + 1) - 0.375) / (n + 0.25)     # Blom
    th = np.array([NormalDist().inv_cdf(q) for q in p])
    return th, (x - x.mean()) / x.std(ddof=1)


# --------------------------------------------------------------------------
# Layouts: shapes of figure that plain subplots get wrong.
# --------------------------------------------------------------------------
def _tight_stack(fig):
    eng = fig.get_layout_engine()
    if eng is not None and hasattr(eng, "set"):
        eng.set(h_pad=0.01, hspace=0)


def ratio_axes(fig, ratio: float = 3.0):
    """Main axes over a ratio/residual strip (HEP style), sharing x with no
    gap. Returns (ax, ax_ratio). Draw a reference line at 1 (or 0) on
    ax_ratio and label its y axis "Ratio" / "Data / pred."."""
    ax, axr = fig.subplots(2, 1, sharex=True,
                           gridspec_kw=dict(height_ratios=[ratio, 1]))
    _tight_stack(fig)
    ax.tick_params(labelbottom=False)
    return ax, axr


def broken_axis(fig, top_ylim, bottom_ylim, ratio: float = 1.0):
    """Two stacked axes that skip an empty y range (never for bars: their
    length is the value). Returns (top, bottom); plot the same data on both."""
    top, bottom = fig.subplots(2, 1, sharex=True,
                               gridspec_kw=dict(height_ratios=[ratio, 1]))
    _tight_stack(fig)
    top.set_ylim(*top_ylim)
    bottom.set_ylim(*bottom_ylim)
    top.spines["bottom"].set_visible(False)
    top.tick_params(bottom=False, labelbottom=False)
    kw = dict(marker=[(-1, -0.5), (1, 0.5)], markersize=5, linestyle="none",
              color=top.spines["left"].get_edgecolor(), mec=top.spines["left"].get_edgecolor(),
              mew=0.6, clip_on=False)
    top.plot([0], [0], transform=top.transAxes, **kw)
    bottom.plot([0], [1], transform=bottom.transAxes, **kw)
    return top, bottom


def marginal_axes(fig, ratio: float = 4.0):
    """Scatter axes with a histogram strip on top and on the right.
    Returns (ax, ax_top, ax_right)."""
    gs = fig.add_gridspec(2, 2, width_ratios=[ratio, 1], height_ratios=[1, ratio])
    ax = fig.add_subplot(gs[1, 0])
    top = fig.add_subplot(gs[0, 0], sharex=ax)
    right = fig.add_subplot(gs[1, 1], sharey=ax)
    for m in (top, right):
        m.tick_params(labelbottom=False, labelleft=False, bottom=m is top,
                      left=m is right)
    top.spines["left"].set_visible(False); top.tick_params(left=False)
    right.spines["bottom"].set_visible(False); right.tick_params(bottom=False)
    top.tick_params(bottom=False); right.tick_params(left=False)
    return ax, top, right


def zoom_inset(ax, bounds, xlim, ylim, color=NEUTRAL):
    """Inset axes magnifying xlim x ylim of ax, with the source box and
    connector lines drawn. bounds = [x0, y0, w, h] in axes fractions.
    Returns the inset; plot (or imshow) the same data into it."""
    ins = ax.inset_axes(bounds, xlim=xlim, ylim=ylim)
    for sp in ins.spines.values():
        sp.set_visible(True); sp.set_edgecolor(color)
    ins.tick_params(labelsize=mpl.rcParams["xtick.labelsize"])
    ax.indicate_inset_zoom(ins, edgecolor=color, alpha=1, lw=0.6)
    return ins


def beeswarm(ax, data: Sequence, labels: Sequence[str], colors=None,
             size: float = 3.0, focal=None, positions=None):
    """Every point, packed sideways so none overlap (small n). size = marker
    diameter in pt. Sets the y limits from the data first: set your own
    ylim before calling if you need others. Returns the PathCollections."""
    positions = np.arange(len(data)) if positions is None else positions
    allv = np.concatenate([np.asarray(d, float) for d in data])
    if ax.get_autoscaley_on():
        pad = 0.06 * (allv.max() - allv.min() or 1)
        ax.set_ylim(allv.min() - pad, allv.max() + pad)
    ax.set_xlim(positions[0] - 0.6, positions[-1] + 0.6)
    ax.figure.draw_without_rendering()          # final axes size
    to_px = ax.transData
    d = size * ax.figure.dpi / 72
    px_per_x = abs(to_px.transform((1, 0))[0] - to_px.transform((0, 0))[0])
    cols = []
    for k, (pos, vals) in enumerate(zip(positions, data)):
        vals = np.asarray(vals, float)
        ypx = to_px.transform(np.c_[np.zeros_like(vals), vals])[:, 1]
        placed = []                            # (x_px, y_px)
        xs = np.zeros(len(vals))
        for i in np.argsort(ypx):
            for step in range(len(vals) * 2 + 1):
                off = (step + 1) // 2 * (1 if step % 2 else -1) * d * 0.5
                if all((off - px) ** 2 + (ypx[i] - py) ** 2 >= (0.98 * d) ** 2
                       for px, py in placed if abs(ypx[i] - py) < d):
                    break
            placed.append((off, ypx[i]))
            xs[i] = off / px_per_x
        c = (colors[k] if colors is not None else
             FOCAL if labels[k] == focal else NEUTRAL)
        cols.append(ax.scatter(pos + xs, vals, s=size ** 2, color=c,
                               edgecolor="white", linewidth=0.3, zorder=3))
    ax.set_xticks(positions, labels)
    ax.tick_params(axis="x", length=0)
    return cols


def squarify(sizes, x: float, y: float, w: float, h: float):
    """Squarified treemap layout (Bruls et al. 2000). sizes sorted largest
    first gives the squarest boxes. Returns [(x, y, w, h)] in input order."""
    sizes = np.asarray(sizes, float)
    order = np.argsort(-sizes, kind="mergesort")
    vals = list(sizes[order] * w * h / sizes.sum())
    rects = []

    def worst(row, side):
        s = sum(row)
        return max(max(side ** 2 * r / s ** 2, s ** 2 / (side ** 2 * r)) for r in row)

    while vals:
        side = min(w, h)
        row = [vals.pop(0)]
        while vals and worst(row + [vals[0]], side) <= worst(row, side):
            row.append(vals.pop(0))
        s = sum(row)
        if w >= h:                               # fill a column on the left
            cw, cy = s / h, y
            for r in row:
                rects.append((x, cy, cw, r / cw)); cy += r / cw
            x, w = x + cw, w - cw
        else:                                    # fill a row at the bottom
            rh, cx = s / w, x
            for r in row:
                rects.append((cx, y, r / rh, rh)); cx += r / rh
            y, h = y + rh, h - rh
    out = [None] * len(sizes)
    for k, i in enumerate(order):
        out[i] = rects[k]
    return out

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
from typing import Dict, Iterable, Optional, Sequence

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import colors as mcolors
from matplotlib.ticker import FuncFormatter

# --------------------------------------------------------------------------
# Venue geometry (inches). Text width = full; column width = half.
# NeurIPS / ICLR are single column (5.5 in text block); "half" is a
# side-by-side subfigure. ICML is two-column (3.25 in column, 6.75 in page).
# --------------------------------------------------------------------------
VENUES = {
    "neurips": dict(full=5.5, half=2.7, base=9),
    "iclr": dict(full=5.5, half=2.7, base=9),
    "icml": dict(full=6.75, half=3.25, base=9),
    "cvpr": dict(full=6.875, half=3.25, base=9),
    "arxiv": dict(full=6.5, half=3.2, base=9),
    "slide": dict(full=13.33, half=6.4, base=20),
}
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


def set_style(venue: str = "neurips", font: str = "serif",
              sizes: Optional[Sequence[float]] = None,
              usetex: bool = False, grid: bool = False) -> None:
    """Apply the paper style globally.

    venue : key of VENUES (sets default sizes)
    font  : "serif" (Times, matches NeurIPS/ICML/ICLR body), "sans", or "cm"
            (Computer Modern, matches default LaTeX / arXiv)
    sizes : (labels, legend+annotations, ticks) in pt. Default (9, 8, 7);
            7 pt is the smallest size that stays readable in print.
    usetex: render all text with your LaTeX install (slower, exact match).
    grid  : light horizontal grid on the value axis.
    """
    v = VENUES[venue]
    base = v["base"]
    big, mid, small = sizes if sizes else (base, base - 1, base - 2)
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
        "axes.prop_cycle": mpl.cycler(color=OKABE_ITO),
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


def save(fig, stem: str, formats: Iterable[str] = ("pdf", "png")):
    """Save a vector PDF for LaTeX plus a PNG for slides/README."""
    for f in formats:
        fig.savefig(f"{stem}.{f}")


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
    focal      : name of the proposed method: hatched and bold value labels.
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
    best = np.nanargmax(vals, axis=0)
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
                    or (annotate == "best" and best[j] == i))
            if not show or np.isnan(vals[i, j]):
                continue
            weight = "bold" if (bold_best and (is_focal or (focal is None and best[j] == i))) else "normal"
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
    Labels are nudged apart vertically so they never overlap."""
    labels = labels or [l.get_label() for l in lines]
    fs = mpl.rcParams["legend.fontsize"]
    gap = min_gap_pt or fs * 1.15
    pts = []
    for ln in lines:
        xd, yd = ln.get_xdata(), ln.get_ydata()
        xy = ax.transData.transform((xd[-1], yd[-1]))
        pts.append([xy[1], ln])
    order = sorted(range(len(pts)), key=lambda i: pts[i][0])
    ys = [pts[i][0] for i in order]
    dpi_scale = ax.figure.dpi / 72
    for a in range(1, len(ys)):          # push upward to keep a gap
        ys[a] = max(ys[a], ys[a - 1] + gap * dpi_scale)
    for idx, y in zip(order, ys):
        ln = pts[idx][1]
        xd = ln.get_xdata()
        x_disp = ax.transData.transform((xd[-1], 0))[0]
        xa, ya = ax.transAxes.inverted().transform((x_disp, y))
        ax.annotate(labels[lines.index(ln)], (xa, ya), xycoords="axes fraction",
                    xytext=(dx, 0), textcoords="offset points", va="center",
                    ha="left", color=ln.get_color(), fontsize=fs,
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


def annotated_heatmap(ax, M, rows, cols, cmap: str = "RdBu", center: float = 0.0,
                      fmt: str = "{:+.1f}", cbar_label: Optional[str] = None,
                      vlim: Optional[float] = None, bold_mask=None):
    """Heatmap with the value printed in every cell, diverging around
    `center` (e.g. 0 for deltas vs the full model)."""
    M = np.asarray(M, dtype=float)
    vlim = vlim or np.nanmax(np.abs(M - center))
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
            ax.text(j, i, fmt.format(M[i, j]), ha="center", va="center",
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


# --------------------------------------------------------------------------
# LaTeX tables (booktabs): bold best, underline second, grey ± std
# --------------------------------------------------------------------------
def booktabs_table(rows: Sequence[str], cols: Sequence[str], mean, std=None,
                   higher_better: Sequence[bool] = None, fmt: str = "{:.1f}",
                   highlight_row: Optional[str] = None, caption: str = "",
                   label: str = "tab:results", groups=None) -> str:
    """Return a complete LaTeX table string.

    Needs in your preamble: \\usepackage{booktabs,xcolor,colortbl}
    groups : optional list of (title, n_cols) for a spanning header row.
    highlight_row : row name to shade (usually "Ours").
    """
    mean = np.asarray(mean, dtype=float)
    std = None if std is None else np.asarray(std, dtype=float)
    nr, nc = mean.shape
    hb = higher_better if higher_better is not None else [True] * nc
    rank = np.zeros_like(mean, dtype=int)
    for j in range(nc):
        col = mean[:, j] if hb[j] else -mean[:, j]
        order = np.argsort(-col)
        rank[order[0], j] = 1
        if nr > 1:
            rank[order[1], j] = 2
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
            s = fmt.format(mean[i, j])
            if rank[i, j] == 1:
                s = rf"\textbf{{{s}}}"
            elif rank[i, j] == 2:
                s = rf"\underline{{{s}}}"
            if std is not None:
                s += rf"{{\scriptsize\color{{gray}}$\pm${fmt.format(std[i, j])}}}"
            cells.append(s)
        prefix = r"\rowcolor{blue!6} " if r == highlight_row else ""
        name = rf"\textbf{{{r}}}" if r == highlight_row else r
        if r == highlight_row and i > 0:
            out.append(r"\midrule")
        out.append(prefix + name + " & " + " & ".join(cells) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(out)

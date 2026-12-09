"""22. Biology and medicine: OncoPrint, sequence logo, genome tracks,
mutation lollipop, Hi-C map, ideogram, Ramachandran, oncology waterfall,
medical image slice."""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm
from matplotlib.font_manager import FontProperties
from matplotlib.patches import FancyBboxPatch, Patch, PathPatch, Rectangle
from matplotlib.textpath import TextPath
from matplotlib.transforms import Affine2D

import paperplots as pp
from _registry import recipe

FS = lambda: plt.rcParams["legend.fontsize"]  # noqa: E731
MUT = {"missense": "#009E73", "truncating": "#222222", "amp": "#D55E00", "del": "#0072B2"}


@recipe("OncoPrint (alterations per gene and sample)", width="full", aspect=0.36)
def oncoprint(fig):
    rng = np.random.default_rng(0)
    genes = ["TP53", "KRAS", "PIK3CA", "CDKN2A", "EGFR", "PTEN"]
    rate = [0.55, 0.35, 0.25, 0.22, 0.15, 0.12]
    n = 60
    kinds = list(MUT)
    A = np.full((len(genes), n), "", dtype=object)
    for g, r in enumerate(rate):
        hit = rng.random(n) < r
        A[g, hit] = rng.choice(kinds, hit.sum(), p=[0.55, 0.2, 0.15, 0.1])
    key = sum((A[g] != "") * 2 ** (len(genes) - 1 - g) for g in range(len(genes)))
    order = np.argsort(-key, kind="stable")                  # memo sort: top gene first
    A = A[:, order]
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 4], width_ratios=[8, 1], hspace=0.05, wspace=0.02)
    top, main, side = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])
    for g in range(len(genes)):
        y = len(genes) - 1 - g
        for s in range(n):
            main.add_patch(Rectangle((s + 0.1, y + 0.08), 0.8, 0.84, color="#E6E6E6", lw=0))
            k = A[g, s]
            if k in ("amp", "del"):                       # copy number: full-height cell
                main.add_patch(Rectangle((s + 0.1, y + 0.08), 0.8, 0.84, color=MUT[k], lw=0))
            elif k:                                       # mutation: thin centre bar
                main.add_patch(Rectangle((s + 0.1, y + 0.32), 0.8, 0.36, color=MUT[k], lw=0))
    main.set_xlim(0, n)
    main.set_ylim(0, len(genes))
    main.set_yticks(np.arange(len(genes)) + 0.5, genes[::-1])
    main.set_xticks([])
    main.set_xlabel(f"Tumour samples (n = {n})")
    for sp in main.spines.values():
        sp.set_visible(False)
    main.tick_params(axis="y", length=0)
    top.bar(np.arange(n) + 0.5, (A != "").sum(0), width=0.8, color=pp.NEUTRAL, lw=0)
    top.set_xlim(0, n)
    top.set_xticks([])
    top.set_ylabel("Alt.", rotation=0, ha="right", va="center")
    top.set_yticks([0, 4])
    pct = 100 * (A != "").mean(1)
    side.barh(np.arange(len(genes))[::-1] + 0.5, pct, height=0.6, color=pp.NEUTRAL, lw=0)
    for y, p in zip(np.arange(len(genes))[::-1], pct):
        side.text(p + 2, y + 0.5, f"{p:.0f} %", va="center", fontsize=FS())
    side.set_ylim(0, len(genes))
    side.set_xlim(0, 100)
    side.axis("off")
    main.legend(handles=[Patch(color=c, label=k) for k, c in
                         zip(["missense", "truncating", "amplification", "deletion"], MUT.values())],
                ncols=4, loc="upper left", bbox_to_anchor=(0, -0.12), handlelength=1)


@recipe("Sequence logo (motif information content)", width="full", aspect=0.24)
def sequence_logo(fig):
    ax = fig.subplots()
    P = np.array([[.70, .10, .10, .10], [.05, .05, .85, .05], [.25, .25, .25, .25],
                  [.02, .95, .02, .01], [.05, .05, .05, .85], [.40, .10, .40, .10],
                  [.90, .03, .04, .03], [.10, .60, .20, .10], [.30, .20, .20, .30]])
    letters, colors = "ACGT", ["#009E73", "#0072B2", "#E69F00", "#D55E00"]
    fp = FontProperties(family="DejaVu Sans", weight="bold")
    paths = {c: TextPath((0, 0), c, size=1, prop=fp) for c in letters}
    for i, p in enumerate(P):
        info = 2 + np.sum(p * np.log2(p))                    # bits = 2 − entropy
        y = 0.0
        for j in np.argsort(p):                              # largest letter on top
            h = p[j] * info
            path = paths[letters[j]]
            bb = path.get_extents()
            t = Affine2D().translate(-bb.x0, -bb.y0).scale(0.86 / bb.width, h / bb.height) \
                .translate(i + 1 - 0.43, y)
            ax.add_patch(PathPatch(t.transform_path(path), color=colors[j], lw=0))
            y += h
    ax.set_xlim(0.4, len(P) + 0.6)
    ax.set_ylim(0, 2)
    ax.set_xticks(range(1, len(P) + 1))
    ax.set_yticks([0, 1, 2])
    ax.set_xlabel("Position in motif")
    ax.set_ylabel("Bits")


@recipe("Genome track view (browser-style lanes)", width="full", aspect=0.42)
def genome_tracks(fig):
    rng = np.random.default_rng(2)
    x = np.linspace(0, 50, 1000)                              # kb
    axes = fig.subplots(4, 1, sharex=True, gridspec_kw=dict(height_ratios=[0.8, 1.2, 1.2, 0.8],
                                                            hspace=0.15))
    g, cov, chip, cons = axes
    exons = [(6, 8), (12, 13.5), (19, 20), (27, 30)]
    g.hlines(0, 6, 30, color=pp.TEXT, lw=0.8)
    for xa in np.arange(9, 27, 3):
        g.annotate("", (xa + 0.8, 0), (xa, 0), arrowprops=dict(arrowstyle="->", color=pp.TEXT, lw=0.6))
    for a, b in exons:
        g.add_patch(Rectangle((a, -0.3), b - a, 0.6, color=pp.TEXT, lw=0))
    g.text(18, 0.5, "GENE1 (+ strand)", ha="center", va="bottom", fontsize=FS(), style="italic")
    g.hlines(0, 36, 47, color=pp.TEXT, lw=0.8)
    g.add_patch(Rectangle((36, -0.3), 2, 0.6, color=pp.TEXT, lw=0))
    g.add_patch(Rectangle((44, -0.3), 3, 0.6, color=pp.TEXT, lw=0))
    g.text(41.5, 0.5, "GENE2", ha="center", va="bottom", fontsize=FS(), style="italic")
    g.set_ylim(-0.6, 1.4)
    rna = sum(80 * np.exp(-((x - (a + b) / 2) / ((b - a) / 2.5)) ** 4) for a, b in exons)
    rna += sum(30 * np.exp(-((x - c) / 1.2) ** 4) for c in (37, 45.5)) + rng.gamma(1, 1.5, x.size)
    cov.fill_between(x, rna, color=pp.FOCAL, lw=0)
    peaks = 40 * np.exp(-((x - 5.2) / 0.4) ** 2) + 25 * np.exp(-((x - 35.4) / 0.4) ** 2) \
        + 12 * np.exp(-((x - 22) / 0.5) ** 2) + rng.gamma(1, 0.8, x.size)
    chip.fill_between(x, peaks, color="#E69F00", lw=0)
    cs = np.convolve(rng.normal(0, 1, x.size), np.ones(15) / 15, "same") + \
        sum(1.5 * ((x > a) & (x < b)) for a, b in exons)
    cons.fill_between(x, cs, where=cs > 0, color="#009E73", lw=0)
    cons.fill_between(x, cs, where=cs < 0, color=pp.NEUTRAL, lw=0)
    for ax, name in zip(axes, ["Genes", "RNA-seq", "H3K4me3", "PhyloP"]):
        ax.set_ylabel(name, rotation=0, ha="right", va="center")
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="x", length=0)
    for ax in axes[:-1]:
        ax.spines["bottom"].set_visible(False)
    cov.text(50, rna.max(), f"0–{rna.max():.0f}", ha="right", va="top", fontsize=FS(), color=pp.NEUTRAL)
    chip.text(50, peaks.max(), f"0–{peaks.max():.0f}", ha="right", va="top", fontsize=FS(),
              color=pp.NEUTRAL)
    cons.tick_params(axis="x", length=3)
    cons.set_xlim(0, 50)
    cons.set_xlabel("chr7 position (kb from 55,000 kb; simulated)")


@recipe("Mutation lollipop (hits along a protein)", width="full", aspect=0.3)
def mutation_lollipop(fig):
    ax = fig.subplots()
    rng = np.random.default_rng(3)
    L = 393                                                   # TP53 length, real domains
    pos = rng.integers(95, 290, 70)
    counts = rng.integers(1, 6, 70)
    hot = {175: 38, 248: 44, 273: 41, 249: 18, 245: 15, 282: 16}
    pos = np.r_[pos, list(hot)]
    counts = np.r_[counts, list(hot.values())]
    trunc = rng.random(pos.size) < 0.2
    trunc[-len(hot):] = False
    for p, c, t in zip(pos, counts, trunc):
        ax.vlines(p, 0, c, color=pp.NEUTRAL, lw=0.6)
        ax.plot(p, c, "o", ms=2.5 + 0.12 * c, color=MUT["truncating"] if t else MUT["missense"],
                mec="white", mew=0.3, zorder=3)
    for p, c in hot.items():
        if c > 30:
            ax.text(p, c + 3.5, f"R{p}", ha="center", va="bottom", fontsize=FS())
    for a, b, name, col in [(1, 61, "TAD", "#CC79A7"), (94, 292, "DNA-binding", pp.FOCAL),
                            (325, 356, "Tet.", "#E69F00")]:
        ax.add_patch(Rectangle((a, -6), b - a, 4, color=col, lw=0, clip_on=False))
        ax.text((a + b) / 2, -4, name, ha="center", va="center", fontsize=FS(), color=pp._ink(col))
    ax.add_patch(Rectangle((1, -5), L, 2, color="#D9D9D9", lw=0, zorder=0, clip_on=False))
    ax.set_xlim(0, L + 5)
    ax.set_ylim(-6, 52)
    ax.spines["bottom"].set_position(("data", -6))
    ax.set_yticks([0, 10, 20, 30, 40])
    ax.set_xlabel("TP53 amino-acid position (counts simulated)")
    ax.set_ylabel("Mutations")
    ax.legend(handles=[plt.Line2D([], [], marker="o", ls="", color=MUT["missense"], label="missense"),
                       plt.Line2D([], [], marker="o", ls="", color=MUT["truncating"], label="truncating")],
              loc="upper right")


@recipe("Hi-C contact map (TADs)", aspect=1.0)
def hic_map(fig):
    ax = fig.subplots()
    rng = np.random.default_rng(4)
    n = 120
    i, j = np.indices((n, n))
    d = np.abs(i - j) + 1
    M = 200 * d ** -1.0
    bounds = [0, 22, 50, 64, 95, 120]
    for a, b in zip(bounds[:-1], bounds[1:]):
        blk = (i >= a) & (i < b) & (j >= a) & (j < b)
        M[blk] *= 3.0                                          # enriched inside a domain
    M = rng.poisson(M) + 1
    M = np.triu(M) + np.triu(M, 1).T
    m = ax.imshow(M, cmap="Reds", norm=LogNorm(vmin=1, vmax=M.max()), interpolation="nearest")
    for a, b in zip(bounds[:-1], bounds[1:]):
        ax.plot([a - 0.5, b - 0.5, b - 0.5], [a - 0.5, a - 0.5, b - 0.5], color=pp.TEXT, lw=0.7, ls="--")
    ticks = [0, 40, 80, 119]
    ax.set_xticks(ticks, [f"{t * 25 / 1000:.0f}" if t != 119 else "3" for t in ticks])
    ax.set_yticks(ticks, [f"{t * 25 / 1000:.0f}" if t != 119 else "3" for t in ticks])
    ax.set_xlabel("Position (Mb, 25 kb bins)")
    ax.set_ylabel("Position (Mb)")
    cb = fig.colorbar(m, ax=ax, fraction=0.046, pad=0.03)
    cb.set_label("Contacts (log)")
    cb.outline.set_visible(False)


# GRCh38 chromosome lengths and approximate centromere midpoints (Mb, UCSC)
CHROM = {"1": (248.96, 123.4), "2": (242.19, 93.9), "3": (198.30, 90.9), "4": (190.22, 50.0),
         "5": (181.54, 48.8), "6": (170.81, 59.8), "7": (159.35, 60.1), "8": (145.14, 45.2),
         "9": (138.39, 43.0), "10": (133.80, 39.8), "11": (135.09, 53.4), "12": (133.28, 35.5),
         "13": (114.36, 17.7), "14": (107.04, 17.2), "15": (101.99, 19.0), "16": (90.34, 36.8),
         "17": (83.26, 25.1), "18": (80.37, 18.5), "19": (58.62, 26.2), "20": (64.44, 28.1),
         "21": (46.71, 12.0), "22": (50.82, 15.0), "X": (156.04, 60.6)}


@recipe("Ideogram (genome-wide hits by chromosome)", width="full", aspect=0.36)
def ideogram(fig):
    ax = fig.subplots()
    rng = np.random.default_rng(5)
    w = 0.42
    for k, (name, (L, cen)) in enumerate(CHROM.items()):
        for a, b in ((0, cen - 1.5), (cen + 1.5, L)):          # p arm, q arm
            ax.add_patch(FancyBboxPatch((k - w / 2, a), w, b - a, boxstyle="round,pad=0,rounding_size=0.2",
                                        mutation_aspect=14, fc="#E6E6E6", ec=pp.NEUTRAL, lw=0.5))
        hits = rng.uniform(0, L, rng.poisson(L / 60))
        ax.hlines(hits, k - w / 2, k + w / 2, color="#D55E00", lw=1.0)
    ax.set_xticks(range(len(CHROM)), list(CHROM))
    ax.set_xlim(-0.7, len(CHROM) - 0.3)
    ax.set_ylim(255, -5)                                       # p-arm on top
    ax.set_ylabel("Position (Mb)")
    ax.set_xlabel("Chromosome (GRCh38 lengths)")
    ax.tick_params(axis="x", length=0)
    ax.spines["bottom"].set_visible(False)
    ax.legend(handles=[plt.Line2D([], [], color="#D55E00", lw=1, label="associated locus (simulated)")],
              loc="lower right")


@recipe("Ramachandran plot (backbone angles)", aspect=1.0)
def ramachandran(fig):
    ax = fig.subplots()
    rng = np.random.default_rng(6)

    modes = [((-63, -43), (10, 10), .55), ((-120, 130), (18, 15), .35), ((60, 45), (10, 10), .05)]

    def sample(n):
        parts = [rng.normal([-63, -43], [10, 10], (int(n * .55), 2)),      # alpha helix
                 rng.normal([-120, 130], [18, 15], (int(n * .35), 2)),     # beta sheet
                 rng.normal([60, 45], [10, 10], (int(n * .05), 2)),        # left-handed
                 rng.uniform(-180, 180, (int(n * .05), 2))]
        return np.vstack(parts)
    g = np.linspace(-180, 180, 241)                          # reference density on a grid
    X, Y = np.meshgrid(g, g)
    D = sum(w * np.exp(-0.5 * (((X - m[0]) / sd[0]) ** 2 + ((Y - m[1]) / sd[1]) ** 2)) / (sd[0] * sd[1])
            for m, sd, w in modes)
    Ds = np.sort(D.ravel())[::-1]
    cdf = np.cumsum(Ds) / Ds.sum()
    lv = sorted({Ds[np.searchsorted(cdf, p)] for p in (0.98, 0.80)})
    ax.contourf(g, g, D, levels=lv + [D.max()], colors=["#DCE3FA", "#AEB9F7"])
    pts = sample(300)
    ax.scatter(pts[:, 0], pts[:, 1], s=3, color=pp.TEXT, lw=0)
    fs = FS()
    for (x, y), t in (((-63, -43), r"$\alpha$"), ((-120, 130), r"$\beta$"), ((60, 45), r"L$\alpha$")):
        ax.text(x + 34, y + 30, t, fontsize=fs + 1, color=pp.FOCAL)
    ax.set_xlim(-180, 180)
    ax.set_ylim(-180, 180)
    ax.set_xticks([-180, -90, 0, 90, 180])
    ax.set_yticks([-180, -90, 0, 90, 180])
    ax.set_aspect("equal")
    ax.set_xlabel(r"$\phi$ (°)")
    ax.set_ylabel(r"$\psi$ (°)")
    ax.set_title("shading: regions holding 80 % / 98 % of residues", fontsize=fs, loc="left")


@recipe("Waterfall plot (best tumour response per patient)", width="full", aspect=0.3)
def onco_waterfall(fig):
    ax = fig.subplots()
    rng = np.random.default_rng(7)
    ch = np.clip(rng.normal(-22, 35, 48), -100, 80)
    ch[:3] = -100
    ch = np.sort(ch)[::-1]                                     # worst on the left
    cat = np.where(ch >= 20, "PD", np.where(ch <= -100, "CR", np.where(ch <= -30, "PR", "SD")))
    col = {"PD": "#D55E00", "SD": "#B9B9B9", "PR": pp.lighten(pp.FOCAL, 0.35), "CR": pp.FOCAL}
    ax.bar(np.arange(ch.size), ch, color=[col[c] for c in cat], width=0.8, lw=0)
    ax.axhline(20, color=pp.TEXT, lw=0.6, ls="--")
    ax.axhline(-30, color=pp.TEXT, lw=0.6, ls="--")
    ax.axhline(0, color=pp.TEXT, lw=0.7)
    ax.text(ch.size - 0.5, 22, "+20 %", ha="right", va="bottom", fontsize=FS())
    ax.text(-0.5, -32, "−30 %", ha="left", va="top", fontsize=FS())
    ax.set_xticks([])
    ax.spines["bottom"].set_visible(False)
    ax.set_xlim(-1, ch.size)
    ax.set_ylim(-105, 85)
    ax.set_yticks([-100, -50, 0, 50])
    ax.set_ylabel("Best change in\ntumour size (%)")
    ax.set_xlabel(f"Patients (n = {ch.size}), sorted")
    ax.legend(handles=[Patch(color=col[k], label=f"{k} ({(cat == k).sum()})") for k in col],
              ncols=4, loc="lower left", bbox_to_anchor=(0, 1))


def _phantom(n=256):
    """Modified Shepp–Logan head phantom (a standard CT test image)."""
    E = [(1, .69, .92, 0, 0, 0), (-.8, .6624, .874, 0, -.0184, 0), (-.2, .11, .31, .22, 0, -18),
         (-.2, .16, .41, -.22, 0, 18), (.1, .21, .25, 0, .35, 0), (.1, .046, .046, 0, .1, 0),
         (.1, .046, .046, 0, -.1, 0), (.1, .046, .023, -.08, -.605, 0), (.1, .023, .023, 0, -.606, 0),
         (.1, .023, .046, .06, -.605, 0)]
    y, x = np.mgrid[1.12:-1.12:n * 1j, -1.12:1.12:n * 1j]       # margin for labels
    img = np.zeros((n, n))
    for v, a, b, x0, y0, phi in E:
        t = np.radians(phi)
        xr = (x - x0) * np.cos(t) + (y - y0) * np.sin(t)
        yr = -(x - x0) * np.sin(t) + (y - y0) * np.cos(t)
        img[(xr / a) ** 2 + (yr / b) ** 2 <= 1] += v
    return img


@recipe("Medical image slice (scale bar, orientation, ROI)", aspect=1.08)
def medical_slice(fig):
    ax = fig.subplots()
    n = 256
    img = _phantom(n) + np.random.default_rng(8).normal(0, 0.02, (n, n))
    ax.imshow(img, cmap="gray", vmin=0, vmax=0.5, interpolation="nearest")
    yy, xx = np.mgrid[:n, :n]
    roi = ((xx - 147) / 12) ** 2 + ((yy - 80) / 15) ** 2
    ax.contour(roi, levels=[1], colors=["#E69F00"], linewidths=1.0)
    ax.text(162, 62, "ROI", color="#E69F00", fontsize=FS(), va="bottom")
    px_mm = 270 / n                                            # 27 cm field of view
    bar = 50 / px_mm                                           # 5 cm
    ax.plot([n - 18 - bar, n - 18], [n - 16, n - 16], color="white", lw=2, solid_capstyle="butt")
    ax.text(n - 18 - bar / 2, n - 22, "5 cm", color="white", ha="center", va="bottom", fontsize=FS())
    for (x, y), t in (((7, n / 2), "R"), ((n - 7, n / 2), "L"), ((n / 2, 7), "A"), ((n / 2, n - 7), "P")):
        ax.text(x, y, t, color="white", ha="center", va="center", fontsize=FS(), fontweight="bold")
    ax.set_axis_off()
    ax.set_title("Shepp–Logan phantom (stand-in for a CT slice)", fontsize=FS(), loc="left")

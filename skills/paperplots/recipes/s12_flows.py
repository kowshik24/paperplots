"""12. Flows, graphs, networks, hierarchies."""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import PathPatch, Rectangle, Wedge
from matplotlib.path import Path

import paperplots as pp
from _registry import recipe


def _ribbon(ax, x0, y0a, y0b, x1, y1a, y1b, color, alpha=0.35):
    """Filled S-curve band from [y0a, y0b] at x0 to [y1a, y1b] at x1."""
    xm = (x0 + x1) / 2
    verts = [(x0, y0a), (xm, y0a), (xm, y1a), (x1, y1a), (x1, y1b),
             (xm, y1b), (xm, y0b), (x0, y0b), (x0, y0a)]
    codes = [Path.MOVETO, Path.CURVE4, Path.CURVE4, Path.CURVE4, Path.LINETO,
             Path.CURVE4, Path.CURVE4, Path.CURVE4, Path.CLOSEPOLY]
    ax.add_patch(PathPatch(Path(verts, codes), fc=color, ec="none", alpha=alpha))


def _flow_plot(ax, stages, flows, colors, gap=0.03, w=0.06, by="source"):
    """stages: list of lists of node names; flows: {(stage, src, dst): value}
    between consecutive stages. Nodes are stacked bars; ribbons join them."""
    total = sum(v for (s, _, _), v in flows.items() if s == 0)
    pos = {}
    for s, nodes in enumerate(stages):
        size = {n: max(sum(v for (st, a, b), v in flows.items() if st == s and a == n),
                       sum(v for (st, a, b), v in flows.items() if st == s - 1 and b == n))
                for n in nodes}
        y = 1.0
        for n in nodes:
            h = size[n] / total * (1 - gap * (len(nodes) - 1))
            pos[(s, n)] = [y - h, y, y, y]       # bottom, top, out-cursor, in-cursor
            y -= h + gap
            ax.add_patch(Rectangle((s - w / 2, pos[(s, n)][0]), w, h,
                                   fc=colors.get(n, pp.TEXT), ec="none"))
    for (s, a, b), v in flows.items():
        h = v / total * (1 - gap * (len(stages[s]) - 1))
        h1 = v / total * (1 - gap * (len(stages[s + 1]) - 1))
        pa, pb = pos[(s, a)], pos[(s + 1, b)]
        _ribbon(ax, s + w / 2, pa[2], pa[2] - h, s + 1 - w / 2, pb[3], pb[3] - h1,
                colors.get(a if by == "source" else b, pp.NEUTRAL))
        pa[2] -= h
        pb[3] -= h1
    return pos


@recipe("Sankey (data filtering)", width="full", aspect=0.42)
def sankey(fig):
    ax = fig.subplots()
    stages = [["Raw web"], ["Kept", "Dedup."], ["Train", "Quality filter"]]
    flows = {(0, "Raw web", "Kept"): 60, (0, "Raw web", "Dedup."): 40,
             (1, "Kept", "Train"): 35, (1, "Kept", "Quality filter"): 25}
    colors = {"Raw web": pp.NEUTRAL, "Kept": pp.FOCAL, "Dedup.": "#C9C9C9",
              "Train": pp.FOCAL, "Quality filter": "#C9C9C9"}
    pos = _flow_plot(ax, stages, flows, colors, by="target")
    fs = plt.rcParams["legend.fontsize"]
    for (s, n), (lo, hi, *_) in pos.items():
        v = {"Raw web": 100, "Kept": 60, "Dedup.": 40, "Train": 35, "Quality filter": 25}[n]
        ax.text(s + (0.05 if s < 2 else -0.05), (lo + hi) / 2, f"{n}\n{v}B tokens",
                ha="left" if s < 2 else "right", va="center", fontsize=fs)
    ax.set_xlim(-0.06, 2.06)
    ax.set_ylim(-0.02, 1.02)
    ax.axis("off")


@recipe("Alluvial (category change across steps)", width="full", aspect=0.42)
def alluvial(fig):
    ax = fig.subplots()
    labels = ["Correct", "Partial", "Wrong"]
    colors = {"Correct": pp.FOCAL, "Partial": "#AEB9F7", "Wrong": "#C9C9C9"}
    stages = [labels] * 3
    T = {0: [[30, 5, 2], [12, 10, 3], [6, 8, 24]], 1: [[44, 3, 1], [8, 10, 5], [3, 4, 22]]}
    flows = {(s, labels[i], labels[j]): T[s][i][j] for s in T for i in range(3)
             for j in range(3) if T[s][i][j]}
    pos = _flow_plot(ax, stages, flows, colors)
    for s, step in enumerate(["Step 0", "Self-refine 1", "Self-refine 2"]):
        ax.text(s, 1.04, step, ha="center", va="bottom")
    fs = plt.rcParams["legend.fontsize"]
    for n in labels:
        lo, hi = pos[(0, n)][:2]
        ax.text(-0.05, (lo + hi) / 2, n, ha="right", va="center", fontsize=fs, color=colors[n]
                if n != "Wrong" else pp.TEXT)
    ax.set_xlim(-0.35, 2.06)
    ax.set_ylim(-0.02, 1.1)
    ax.axis("off")


def _spring(n, edges, seed=0, iters=300):
    """Tiny force-directed layout (use networkx.spring_layout for real graphs)."""
    rng = np.random.default_rng(seed)
    p = rng.normal(size=(n, 2))
    for t in range(iters):
        d = p[:, None] - p[None]
        dist = np.linalg.norm(d, axis=-1) + 1e-9
        f = (d / dist[..., None] ** 2 * 0.05).sum(1)          # repulsion
        for a, b in edges:                                    # springs
            v = p[b] - p[a]
            f[a] += v * 0.05; f[b] -= v * 0.05
        p += f * (1 - t / iters)
    return (p - p.mean(0)) / np.abs(p).max()


@recipe("Network graph", aspect=0.85)
def network(fig):
    ax = fig.subplots()
    rng = np.random.default_rng(1)
    groups = np.repeat([0, 1, 2], 8)
    edges = [(i, j) for i in range(24) for j in range(i + 1, 24)
             if rng.random() < (0.35 if groups[i] == groups[j] else 0.02)]
    edges += [(i, i + 1) for i in range(23)                  # no isolated nodes
              if groups[i] == groups[i + 1] and not any(i in e for e in edges)]
    p = _spring(24, edges)
    deg = np.bincount(np.ravel(edges), minlength=24)
    for a, b in edges:
        ax.plot(*p[[a, b]].T, color="#CCCCCC", lw=0.5, zorder=1)
    ax.scatter(*p.T, s=6 + 6 * deg, c=[pp.OKABE_ITO[g] for g in groups],
               edgecolor="white", lw=0.5, zorder=2)
    ax.axis("off")                       # layout coordinates carry no meaning
    ax.text(0.0, 0.0, "size = degree, colour = community", transform=ax.transAxes,
            fontsize=plt.rcParams["xtick.labelsize"], color=pp.NEUTRAL)


@recipe("Tree / dendrogram", aspect=0.75, needs=("scipy",))
def dendrogram(fig):
    from scipy.cluster.hierarchy import dendrogram as dg, linkage
    ax = fig.subplots()
    rng = np.random.default_rng(2)
    names = ["GPT-a", "GPT-b", "Llama-a", "Llama-b", "Llama-c", "Mistral", "Qwen-a", "Qwen-b"]
    X = np.r_[rng.normal(0, .3, (2, 5)), rng.normal(2, .3, (3, 5)), rng.normal(1, .3, (1, 5)),
              rng.normal(-1.5, .3, (2, 5))]
    Z = linkage(X, "average")
    dg(Z, labels=names, ax=ax, orientation="right", color_threshold=1.2,
       above_threshold_color=pp.NEUTRAL, leaf_font_size=plt.rcParams["ytick.labelsize"])
    ax.set_xlabel("Distance between output embeddings")
    ax.spines[["left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)


@recipe("Treemap (dataset makeup)", width="full", aspect=0.4)
def treemap(fig):
    ax = fig.subplots()
    parts = {"Web": 45, "Code": 17, "Books": 12, "Papers": 9, "Math": 7, "Wiki": 5,
             "Dialog": 3, "Other": 2}
    cols = pp.sequential(len(parts), "Blues", lo=0.25, hi=0.9)[::-1]
    rects = pp.squarify(list(parts.values()), 0, 0, 1, 1)
    for (name, v), (x, y, w, h), c in zip(parts.items(), rects, cols):
        ax.add_patch(Rectangle((x, y), w, h, fc=c, ec="white", lw=1.5))
        if w * h > 0.03:
            ax.text(x + 0.008, y + h - 0.02, f"{name}\n{v}%", va="top", color=pp._ink(c),
                    fontsize=plt.rcParams["legend.fontsize"])
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.axis("off")
    ax.text(1, -0.02, "unlabelled: Dialog 3%, Other 2%", ha="right", va="top",
            fontsize=plt.rcParams["xtick.labelsize"], color=pp.NEUTRAL)


@recipe("Sunburst (two-level parts)", aspect=1.0)
def sunburst(fig):
    ax = fig.subplots()
    tree = {"Web": {"English": 30, "Multiling.": 15}, "Code": {"Python": 9, "Other code": 8},
            "Books": {"Fiction": 7, "Non-fic.": 5}, "Science": {"Papers": 9, "Math": 7}}
    base = {"Web": "#4E62D9", "Code": "#E69F00", "Books": "#009E73", "Science": "#CC79A7"}
    total = sum(sum(d.values()) for d in tree.values())
    a = 90
    fs = plt.rcParams["xtick.labelsize"]
    for top, kids in tree.items():
        span = 360 * sum(kids.values()) / total
        ax.add_patch(Wedge((0, 0), 0.6, a - span, a, width=0.3, fc=base[top], ec="white", lw=1))
        mid = np.deg2rad(a - span / 2)
        ax.text(0.45 * np.cos(mid), 0.45 * np.sin(mid), top, ha="center", va="center",
                color="white", fontsize=fs)
        b = a
        for i, (k, v) in enumerate(kids.items()):
            s2 = 360 * v / total
            ax.add_patch(Wedge((0, 0), 1.0, b - s2, b, width=0.38,
                               fc=pp.lighten(base[top], 0.25 + 0.3 * i), ec="white", lw=1))
            m2 = np.deg2rad(b - s2 / 2)
            ax.text(0.81 * np.cos(m2), 0.81 * np.sin(m2), k, ha="center", va="center",
                    fontsize=fs)
            b -= s2
        a -= span
    ax.set_xlim(-1.05, 1.05); ax.set_ylim(-1.05, 1.05)
    ax.set_aspect("equal")
    ax.axis("off")


@recipe("Chord diagram", aspect=1.0)
def chord(fig):
    ax = fig.subplots()
    names = ["Math", "Code", "Science", "Writing"]
    M = np.array([[0, 12, 8, 2], [12, 0, 5, 3], [8, 5, 0, 6], [2, 3, 6, 0]], float)
    tot = M.sum(1)
    gap = 6
    span = (360 - gap * len(names)) * tot / tot.sum()
    starts = np.r_[0, np.cumsum(span + gap)][:-1]
    cursor = starts.copy()
    cols = pp.OKABE_ITO[:4]
    pt = lambda deg, r=0.9: (r * np.cos(np.deg2rad(deg)), r * np.sin(np.deg2rad(deg)))
    for i in range(len(names)):
        ax.add_patch(Wedge((0, 0), 1.0, starts[i], starts[i] + span[i], width=0.08,
                           fc=cols[i], ec="none"))
        mid = starts[i] + span[i] / 2
        x, y = pt(mid, 1.1)
        ax.text(x, y, names[i], ha="center", va="center")
    unit = span / tot
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            if M[i, j] == 0:
                continue
            a0, a1 = cursor[i], cursor[i] + M[i, j] * unit[i]
            b0, b1 = cursor[j], cursor[j] + M[i, j] * unit[j]
            cursor[i], cursor[j] = a1, b1
            verts = [pt(a0), (0, 0), pt(b1), pt(b1), pt(b0), (0, 0), pt(a1), pt(a1), pt(a0)]
            codes = [Path.MOVETO, Path.CURVE3, Path.CURVE3, Path.LINETO, Path.LINETO,
                     Path.CURVE3, Path.CURVE3, Path.LINETO, Path.CLOSEPOLY]
            ax.add_patch(PathPatch(Path(verts, codes), fc=cols[i], ec="none", alpha=0.4))
    ax.set_xlim(-1.3, 1.3); ax.set_ylim(-1.3, 1.3)
    ax.set_aspect("equal")
    ax.axis("off")

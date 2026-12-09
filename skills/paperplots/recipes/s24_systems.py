"""24. Systems and performance: roofline, flame graph, throughput vs batch
size, GPU memory timeline."""
import matplotlib.pyplot as plt
import numpy as np

import paperplots as pp
from _registry import recipe

FS = lambda: plt.rcParams["legend.fontsize"]  # noqa: E731


@recipe("Roofline (compute vs memory bound)", aspect=0.85)
def roofline(fig):
    ax = fig.subplots()
    peak, bw = 312.0, 2.0                       # A100: 312 TFLOP/s bf16 dense, ~2.0 TB/s HBM
    ai = np.logspace(-1, 4, 200)
    ax.loglog(ai, np.minimum(peak, bw * ai), color=pp.TEXT, lw=1.4)
    ridge = peak / bw
    ax.axvline(ridge, color=pp.NEUTRAL, lw=0.6, ls=":")
    ax.text(ridge * 1.15, 0.13, f"ridge {ridge:.0f} FLOP/B", fontsize=FS(), color=pp.NEUTRAL,
            ha="left", va="bottom")
    kernels = {"LayerNorm": (0.6, 0.9), "Decode attn.": (1.5, 2.4), "Softmax": (2.5, 3.8),
               "Prefill attn.": (180, 150), "GEMM 8k": (1500, 270)}
    for name, (x, y) in kernels.items():
        col = pp.FOCAL if name.startswith("Decode") else pp.NEUTRAL
        ax.plot(x, y, "o", color=col, ms=4)
        ax.annotate(name, (x, y), xytext=(6, -6), textcoords="offset points",   # below the roof
                    fontsize=FS(), color=col, ha="left", va="top")
    ax.text(ridge / 1.3, 520, "← memory bound", fontsize=FS(), color=pp.NEUTRAL, ha="right")
    ax.text(ridge * 1.3, 520, "compute bound →", fontsize=FS(), color=pp.NEUTRAL, ha="left")
    ax.set_xlim(0.1, 1e4)
    ax.set_ylim(0.1, 1000)
    ax.set_xticks([0.1, 1, 10, 100, 1000, 10000], ["0.1", "1", "10", "100", "1000", "10 000"])
    ax.set_yticks([0.1, 1, 10, 100], ["0.1", "1", "10", "100"])
    ax.set_xlabel("Arithmetic intensity (FLOP / byte)")
    ax.set_ylabel("Attainable TFLOP/s")
    ax.set_title("A100 roof; kernel points illustrative", fontsize=FS(), loc="left")


@recipe("Flame graph (profiler stacks)", width="full", aspect=0.3)
def flame_graph(fig):
    ax = fig.subplots()
    tree = ("train_step", 100, [
        ("forward", 38, [("attention", 22, [("matmul", 12, []), ("softmax", 6, []), ("rope", 3, [])]),
                         ("mlp", 14, [("matmul", 11, []), ("gelu", 2, [])])]),
        ("backward", 46, [("attention_bwd", 25, [("matmul", 16, []), ("softmax_bwd", 7, [])]),
                          ("mlp_bwd", 19, [("matmul", 16, [])])]),
        ("optimizer", 9, [("adam", 7, [])]),
        ("dataloader", 5, [])])
    warm = ["#F4A261", "#E9C46A", "#E76F51", "#F2CC8F", "#EE9B6D"]
    fs = FS()

    def draw(node, x, depth, k):
        name, w, kids = node
        c = warm[(depth + k) % len(warm)]
        ax.add_patch(plt.Rectangle((x, depth), w, 0.92, fc=c, ec="white", lw=0.8))
        if w >= 0.8 * len(name) + 1:                     # label only frames wide enough
            ax.text(x + 0.4, depth + 0.46, name, va="center", fontsize=fs, color=pp.TEXT)
        xx = x
        for i, kid in enumerate(kids):
            draw(kid, xx, depth + 1, k + i + 1)
            xx += kid[1]
    draw(tree, 0, 0, 0)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 4)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Share of samples (%): width = time spent, callees stacked above callers")


@recipe("Throughput and latency vs batch size", width="full", aspect=0.32)
def throughput_batch(fig):
    a, b = fig.subplots(1, 2)
    bs = 2.0 ** np.arange(0, 9)
    for name, peak, half, oom, col in [("Ours", 9800, 24, None, pp.FOCAL),
                                       ("Baseline", 6100, 20, 128, pp.NEUTRAL)]:
        keep = bs <= (oom or bs.max())
        thr = peak * bs / (bs + half)
        lat = 18 + bs * 1000 / peak * 1.6
        a.plot(bs[keep], thr[keep] / 1000, color=col, marker="o", ms=3, label=name)
        b.plot(bs[keep], lat[keep], color=col, marker="o", ms=3)
        if oom:
            nxt = bs[~keep][0]
            a.plot(nxt, thr[keep][-1] / 1000, "x", color="#D55E00", ms=6, mew=1.4)   # failed run
            a.annotate("OOM", (nxt, thr[keep][-1] / 1000), xytext=(0, -12), textcoords="offset points",
                       ha="center", fontsize=FS(), color="#D55E00")
    for ax in (a, b):
        ax.set_xscale("log", base=2)
        ax.set_xticks(bs, [f"{int(v)}" for v in bs])
        ax.xaxis.set_minor_formatter(plt.NullFormatter())
        ax.set_xlabel("Batch size")
    a.set_ylabel("Throughput (k tokens/s)")
    a.set_ylim(0, 10.5)
    a.legend(loc="upper left")
    b.set_ylabel("Latency per step (ms)")
    b.set_ylim(0, None)


@recipe("GPU memory timeline (one training step)", width="full", aspect=0.3)
def memory_timeline(fig):
    ax = fig.subplots()
    t = np.linspace(0, 100, 600)                                   # ms
    weights = np.full_like(t, 14.0)
    optim = np.full_like(t, 28.0)
    act = np.where(t < 40, 30 * t / 40, np.where(t < 85, 30 * (85 - t) / 45, 0))
    grads = np.where(t < 40, 0, np.where(t < 85, 14 * (t - 40) / 45, np.where(t < 95, 14, 0)))
    parts = [weights, optim, grads, act]
    names = ["weights", "optimizer state", "gradients", "activations"]
    cols = ["#B9B9B9", "#DCDCDC", "#E69F00", pp.FOCAL]
    ax.stackplot(t, parts, colors=cols, labels=names, lw=0)
    total = sum(parts)
    k = np.argmax(total)
    ax.axhline(80, color="#D55E00", lw=0.8, ls="--")
    ax.text(1, 81, "80 GB capacity", fontsize=FS(), color="#D55E00", va="bottom")
    ax.annotate(f"peak {total[k]:.0f} GB", (t[k], total[k]), xytext=(14, 22), textcoords="offset points",
                fontsize=FS(), arrowprops=dict(arrowstyle="-", color=pp.TEXT, lw=0.6))
    for x0, name in ((20, "forward"), (62, "backward"), (90, "opt.")):
        ax.text(x0, 2, name, ha="center", fontsize=FS(), color=pp.TEXT)
    ax.axvline(40, color=pp.TEXT, lw=0.5, ls=":")
    ax.axvline(85, color=pp.TEXT, lw=0.5, ls=":")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.set_xlabel("Time within step (ms)")
    ax.set_ylabel("Allocated (GB)")
    h, l = ax.get_legend_handles_labels()
    ax.legend(h[::-1], l[::-1], ncols=4, loc="lower left", bbox_to_anchor=(0, 1))

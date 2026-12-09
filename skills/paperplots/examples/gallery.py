"""
Gallery of paper-style figures made with paperplots.py.
All numbers are SYNTHETIC and model names are placeholders: swap in your own.

    python examples/gallery.py   # writes figures into gallery/ (prints any check problems)
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

SKILL = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SKILL))
import paperplots as pp  # noqa: E402

OUT = SKILL / "gallery"
rng = np.random.default_rng(7)


# ---------------------------------------------------------------- 1
def fig_benchmark():
    """Benchmark bars: proposed model hatched, baselines muted (ICML full width)."""
    pp.set_style("icml")
    groups = ["MMLU-Pro", "GPQA", "MATH-500", "AIME", "Code"]
    sub = ["(EM)", "(Pass@1)", "(EM)", "(Pass@1)", "(Percentile)"]
    series = {
        "Ours":         [76.1, 58.7, 89.6, 41.3, 52.4],
        "Ours (prev.)": [66.0, 42.1, 74.9, 17.2, 35.1],
        "Model A 72B":  [71.4, 48.6, 80.3, 23.5, 25.0],
        "Model B 405B": [73.0, 50.8, 73.5, 22.9, 25.6],
        "Model C":      [72.9, 49.5, 74.1, 9.6, 23.1],
        "Model D":      [77.6, 64.2, 78.0, 16.4, 20.8],
    }
    fig, ax = plt.subplots(figsize=pp.figsize("icml", "full", aspect=0.40))
    pp.grouped_bars(ax, groups, series, focal="Ours", sublabels=sub,
                    rotate_values=True, group_width=0.86)
    ax.set_ylabel("Accuracy / percentile (%)")
    ax.set_ylim(0, 100)
    ax.yaxis.grid(True, color=pp.GRID, lw=0.5)
    ax.legend(ncol=6, loc="lower center", bbox_to_anchor=(0.5, 1.0),
              handlelength=1.6)
    return fig, 6.75


# ---------------------------------------------------------------- 2
def fig_vs_human():
    """Win rate against a human reference: bars grow from parity (50 %)."""
    pp.set_style("neurips")
    groups = ["Faithfulness", "Conciseness", "Readability", "Aesthetics", "Overall"]
    series = {"Code input": [45.4, 62.3, 51.3, 54.4, 56.0],
              "Image input": [39.6, 55.0, 57.1, 62.4, 56.8]}
    fig, ax = plt.subplots(figsize=pp.figsize("neurips", "full", aspect=0.42))
    pp.reference_line(ax, 50, "Human parity", color="#A33A3A")
    pp.grouped_bars(ax, groups, series, colors=pp.PASTEL_PAIR, hatch_all=True,
                    edgecolor="#2E2E2E", hatch="////", baseline=50,
                    group_width=0.62, annotate="all", bold_best=False)
    # restore the two hatch colours to darker tones of each fill
    for cont, ec in zip(ax.containers, pp.PASTEL_EDGE):
        for r in cont:
            r.set_edgecolor(ec)
    ax.set_ylim(34, 68)
    ax.set_yticks([35, 40, 45, 50, 55, 60, 65])
    ax.set_ylabel("Win rate vs. human (%)")
    ax.yaxis.grid(True, color=pp.GRID, lw=0.5)
    ax.legend(loc="upper left", ncol=3, bbox_to_anchor=(0.0, 1.02))
    return fig, 5.5


# ---------------------------------------------------------------- 3
def fig_training():
    """Training curves with seed bands, log-x with k/B ticks, scaling law."""
    pp.set_style("neurips")
    fig, axes = plt.subplots(1, 3, figsize=pp.figsize("neurips", "full", aspect=0.36),
)
    fig.get_layout_engine().set(wspace=0.08)
    methods = [("Ours", pp.FOCAL, 2.05), ("AdamW", pp.OKABE_ITO[1], 2.28),
               ("Lion", pp.OKABE_ITO[2], 2.20)]
    steps = np.linspace(1e3, 100e3, 120)
    lines = []
    for name, c, floor in methods:
        runs = [floor + 2.6 * (steps / 1e3) ** -0.55 + rng.normal(0, 0.025, steps.size).cumsum() * 0.08
                for _ in range(5)]
        lines.append(pp.line_with_band(axes[0], steps, runs, name, c, focal=name == "Ours"))
    axes[0].set_xlabel("Training steps")
    axes[0].set_ylabel("Validation loss")
    axes[0].set_title("Lower loss at every step")
    pp.k_axis(axes[0], "x")
    axes[0].set_xticks([0, 50e3, 100e3])
    axes[0].set_ylim(1.9, 5.0)

    tokens = np.logspace(8, 11, 40)
    for name, c, floor in methods:
        top = {"Ours": 74, "AdamW": 68, "Lion": 70}[name]
        runs = [top / (1 + (2e9 / tokens) ** 0.7) + rng.normal(0, 0.8, tokens.size) for _ in range(5)]
        pp.line_with_band(axes[1], tokens, runs, name, c, focal=name == "Ours")
    axes[1].set_xscale("log")
    pp.k_axis(axes[1], "x")
    axes[1].set_xlabel("Training tokens")
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].set_title("Faster to high accuracy")

    C = np.logspace(18, 22, 9)
    L = 1.7 + 9.0 * (C / 1e18) ** -0.155 * np.exp(rng.normal(0, 0.02, C.size))
    axes[2].scatter(C, L, s=14, color=pp.FOCAL, zorder=3, lw=0)
    fitC = np.logspace(17.8, 22.2, 50)
    axes[2].plot(fitC, 1.7 + 9.0 * (fitC / 1e18) ** -0.155, color=pp.NEUTRAL,
                 ls=(0, (4, 2)), lw=1)
    axes[2].set_xscale("log")
    axes[2].set_yscale("log")
    axes[2].set_xlabel("Compute (FLOPs)")
    axes[2].set_ylabel("Loss")
    axes[2].set_title("Smooth power law")
    axes[2].text(0.04, 0.05, r"$L = 1.7 + 9.0\,C^{-0.155}$", transform=axes[2].transAxes,
                 ha="left", va="bottom", fontsize=plt.rcParams["legend.fontsize"])
    axes[2].set_yticks([3, 4, 6, 8])
    axes[2].set_yticks([], minor=True)
    axes[2].yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}"))
    for ax, l in zip(axes, "abc"):
        pp.panel_letter(ax, l, dx=-0.32, dy=1.03)
    fig.legend(handles=lines, loc="outside upper center", ncol=3)
    return fig, 5.5


# ---------------------------------------------------------------- 4
def fig_conservation():
    """2x3 grid: identity scatter on top, log-count histograms below."""
    pp.set_style("neurips")
    fig, axes = plt.subplots(2, 3, figsize=pp.figsize("neurips", "full", aspect=0.58),
)
    fig.get_layout_engine().set(hspace=0.06, wspace=0.02)
    methods = [("Gradient × input", 0.55, 0.3, 2.3),
               ("Integrated gradients", 0.95, 0.04, 2.0),
               ("Ours (LRP-z)", 1.0, 0.0, 1.3)]
    Rf = np.concatenate([rng.uniform(0, 20, 40), rng.uniform(40, 125, 60)])
    for j, (name, slope, noise, tail) in enumerate(methods):
        ax = axes[0, j]
        y = slope * Rf * (1 + rng.normal(0, noise, Rf.size))
        err = np.mean(np.abs(Rf - y))
        pp.identity_scatter(ax, Rf, y, text=rf"$\langle|R_f-\Sigma_p R_p|\rangle = {err:.1f}$",
                            lim=(0, 125))
        ax.set_xlim(-30, 150)
        ax.set_ylim(-30, 150)
        ax.set_xticks([0, 50, 100])
        ax.set_yticks([0, 50, 100])
        ax.set_title(name)
        ax.set_xlabel(r"Output score $R_f$")
        pix = np.abs(rng.standard_exponential(60000) * tail / 4.5)
        pix = pix[pix < tail]
        pp.ramp_hist(axes[1, j], pix, bins=np.linspace(0, 3.2, 33))
        axes[1, j].set_xlim(-0.2, 3.3)
        axes[1, j].set_ylim(0.8, 3e4)
        axes[1, j].set_xticks([0, 1, 2, 3])
        axes[1, j].set_xlabel(r"Pixel relevance $R_p$")
        if j:
            axes[0, j].tick_params(labelleft=False)
            axes[1, j].tick_params(labelleft=False)
    axes[0, 0].set_ylabel(r"Total $\Sigma_p R_p$")
    axes[1, 0].set_ylabel("Count")
    pp.panel_letter(axes[0, 0], "a", dx=-0.34, dy=1.08)
    pp.panel_letter(axes[1, 0], "b", dx=-0.34, dy=1.04)
    return fig, 5.5


# ---------------------------------------------------------------- 5
def fig_ablation_pareto():
    """Ablation heatmap (delta vs full model) + accuracy/latency Pareto plot."""
    pp.set_style("icml")
    fig, (a, b) = plt.subplots(1, 2, figsize=pp.figsize("icml", "full", aspect=0.34),
                               gridspec_kw=dict(width_ratios=[1.15, 1]))
    fig.get_layout_engine().set(wspace=0.06)
    rows = ["− Attention bias", "− Data augmentation", "− LR warmup", "− EMA weights"]
    cols = ["MMLU", "GSM8K", "HumanEval", "ARC-C", "Avg."]
    D = np.array([[-3.1, -5.4, -2.2, -1.8, 0], [-1.2, -2.9, -4.6, -0.9, 0],
                  [-0.8, -1.5, -1.1, -0.6, 0], [-0.3, -0.6, -0.2, -0.4, 0]])
    D[:, -1] = D[:, :-1].mean(1)
    # every delta is negative: sequential map (darker = bigger drop), not diverging
    pp.annotated_heatmap(a, D, rows, cols, cmap="Reds_r", center=None,
                         cbar_label="Δ accuracy vs. full (pts)")
    a.set_title("Every component helps; EMA least")

    names = ["Ours-S", "Ours-M", "Ours-L", "Model A", "Model B", "Model C",
             "Model D", "Model E"]
    lat = np.array([12, 25, 60, 18, 40, 95, 30, 150])
    acc = np.array([71.5, 76.8, 80.9, 66.0, 72.4, 79.1, 69.0, 80.2])
    ours = np.array([n.startswith("Ours") for n in names])
    front = pp.pareto_front(lat, acc)
    fx, fy = lat[front], acc[front]
    b.step(np.r_[fx, 320], np.r_[fy, fy[-1]], where="post", color=pp.NEUTRAL,
           lw=0.8, ls=(0, (3, 2)), zorder=1)
    b.scatter(lat[~ours], acc[~ours], s=18, color="#BDBDBD", edgecolor="#7A7A7A",
              lw=0.5, zorder=3)
    b.plot(lat[ours], acc[ours], color=pp.FOCAL, lw=1.2, zorder=3.5)
    b.scatter(lat[ours], acc[ours], s=26, color=pp.FOCAL, marker="*", zorder=4)
    offs = {"Ours-S": (4, -9), "Ours-M": (-6, 5), "Ours-L": (-6, 5),
            "Model A": (5, -2), "Model B": (5, -6), "Model C": (5, -9),
            "Model D": (5, -2), "Model E": (5, -6)}
    for n, x, y, o in zip(names, lat, acc, ours):
        dx, dy = offs[n]
        b.annotate(n, (x, y), xytext=(dx, dy), textcoords="offset points",
                   ha="center" if dx == 0 else ("left" if dx > 0 else "right"),
                   va="bottom",
                   fontsize=plt.rcParams["xtick.labelsize"],
                   color=pp.FOCAL if o else "#555555",
                   fontweight="bold" if o else "normal")
    b.set_xscale("log")
    b.set_xticks([10, 30, 100])
    b.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}"))
    b.set_xlim(8, 320)
    b.set_ylim(63, 84)
    b.set_xlabel("Latency per sample (ms, log)")
    b.set_ylabel("Accuracy (%)")
    b.set_title("Ours sets the speed–accuracy frontier")
    pp.panel_letter(a, "a", dx=-0.62, dy=1.04)
    pp.panel_letter(b, "b", dx=-0.25, dy=1.04)
    return fig, 6.75


# ---------------------------------------------------------------- 6
def fig_preference_ranking():
    """Head-to-head win/tie/loss + arena-style ranking with 95 % CIs."""
    pp.set_style("icml")
    fig, (a, b) = plt.subplots(1, 2, figsize=pp.figsize("icml", "full", aspect=0.34),
                               gridspec_kw=dict(width_ratios=[1.1, 1]))
    fig.get_layout_engine().set(wspace=0.08)
    pp.win_tie_loss(a, ["vs. Model A", "vs. Model B", "vs. Model C", "vs. Model D"],
                    win=[62, 55, 48, 41], tie=[21, 24, 27, 25], loss=[17, 21, 25, 34])
    a.set_xlabel("Share of human judgements (%)")
    a.set_title("Ours wins every head-to-head", pad=14)
    a.legend(ncol=3, loc="lower left", bbox_to_anchor=(0, 1.0), borderaxespad=0.1,
             handlelength=1.0)

    names = ["Ours", "Model A", "Model B", "Model C", "Model D", "Model E",
             "Model F", "Model G"]
    score = np.array([1251, 1228, 1219, 1196, 1180, 1158, 1131, 1102])
    half = np.array([11, 10, 12, 9, 13, 10, 14, 12])
    pp.dot_ci(b, names, score, score - half, score + half, focal="Ours")
    b.set_xlabel("Arena score (95% CI)")
    b.set_title("Ours ranks first, clear of the next model")
    pp.panel_letter(a, "a", dx=-0.36, dy=1.04)
    pp.panel_letter(b, "b", dx=-0.3, dy=1.04)
    return fig, 6.75


# ---------------------------------------------------------------- 7
def fig_scaling_efficiency():
    """IsoFLOP curves with compute-optimal sizes + per-task gains."""
    pp.set_style("neurips")
    fig, (a, b) = plt.subplots(1, 2, figsize=pp.figsize("neurips", "full", aspect=0.42))
    fig.get_layout_engine().set(wspace=0.06)
    budgets = [1e18, 1e19, 1e20, 1e21]
    N = np.logspace(7.3, 10.7, 60)
    best, curves = [], []
    for C, c in zip(budgets, pp.sequential(len(budgets), lo=0.5)):  # labels stay legible
        D = C / (6 * N)                                   # tokens at fixed compute
        L = 1.69 + 406.4 / N ** 0.34 + 410.7 / D ** 0.28  # synthetic scaling law
        keep = L < 4.2
        curves += a.plot(N[keep], L[keep], color=c, label=f"$10^{{{int(np.log10(C))}}}$")
        i = np.argmin(L)
        best.append((N[i], L[i]))
    bx, by = np.array(best).T
    a.plot(bx, by, color=pp.FOCAL, lw=0.9, ls=(0, (3, 2)), marker="o", ms=3.5,
           zorder=3)
    a.set_xscale("log")
    pp.k_axis(a, "x")
    a.set_xlabel("Parameters")
    a.set_ylabel("Final loss")
    a.set_title("Optimal size grows with compute")
    a.set_ylim(2.2, 4.55)
    a.set_yticks([2.5, 3.0, 3.5, 4.0])
    curves[0].set_label(curves[0].get_label() + " FLOPs")   # unit once

    tasks = ["ARC-C", "BoolQ", "GSM8K", "HellaSwag", "HumanEval", "MATH",
             "MMLU", "PIQA", "TriviaQA", "WinoGrande"]
    delta = [2.1, 0.4, 6.8, -0.3, 4.9, 5.6, 1.7, 0.9, -1.2, 1.1]
    pp.delta_bars(b, tasks, delta)
    b.set_xlabel("Δ accuracy vs. baseline (pts)")
    b.set_title("Gains on 8 of 10 tasks")
    pp.panel_letter(a, "a", dx=-0.22, dy=1.03)
    pp.panel_letter(b, "b", dx=-0.42, dy=1.03)
    pp.label_line_ends(a, curves)                         # last: needs final layout
    return fig, 5.5


# ---------------------------------------------------------------- 8
def fig_calibration_distributions():
    """Reliability diagrams (baseline vs ours) + raincloud with significance."""
    pp.set_style("neurips")
    fig, axes = plt.subplots(1, 3, figsize=pp.figsize("neurips", "full", aspect=0.38),
                             gridspec_kw=dict(width_ratios=[1, 1, 1.25]))
    fig.get_layout_engine().set(wspace=0.05)
    conf = np.clip(rng.beta(5, 1.6, 4000), 0.02, 0.999)
    for ax, shift, name in [(axes[0], 0.14, "Baseline: overconfident"),
                            (axes[1], 0.02, "Ours: calibrated")]:
        correct = rng.uniform(0, 1, conf.size) < np.clip(conf - shift * conf, 0, 1)
        pp.reliability_diagram(ax, conf, correct)
        ax.set_xlabel("Confidence")
        ax.set_title(name)
    axes[0].set_ylabel("Accuracy")
    axes[1].tick_params(labelleft=False)
    fig.legend(handles=axes[0].get_legend_handles_labels()[0],
               loc="outside upper center", ncol=3)

    groups = ["SFT", "DPO", "Ours"]
    data = [rng.normal(m, 0.9, 120) for m in (0.2, 0.7, 1.25)]
    c = axes[2]
    pp.raincloud(c, data, groups, focal="Ours")
    c.set_ylim(-2.5, 4.6)
    pp.sig_bracket(c, 1, 2, 3.9, "p < 0.001")
    c.set_ylabel("Reward-model score")
    c.set_title("Higher reward per prompt")
    for ax, l in zip(axes, "abc"):
        pp.panel_letter(ax, l, dx=-0.3, dy=1.03)
    return fig, 5.5


# ---------------------------------------------------------------- 9
def fig_before_after():
    """Dumbbell of per-language change + ECDF of per-problem scores."""
    pp.set_style("icml")
    fig, (a, b) = plt.subplots(1, 2, figsize=pp.figsize("icml", "full", aspect=0.34))
    fig.get_layout_engine().set(wspace=0.08)
    langs = ["English", "German", "French", "Hindi", "Swahili", "Bengali",
             "Yoruba", "Japanese"]
    before = np.array([82.1, 76.4, 77.0, 58.3, 41.2, 49.8, 33.5, 70.2])
    after = np.array([83.0, 78.9, 79.1, 69.5, 60.4, 64.1, 55.0, 74.8])
    pp.dumbbell(a, langs, before, after, labels=("Base", "Fine-tuned"))
    a.set_xlabel("Accuracy (%)")
    a.set_title("Biggest gains on low-resource languages")
    a.legend(loc="upper right", handletextpad=0.2)

    base = np.clip(rng.beta(2.0, 2.6, 800), 0, 1) * 100
    ours = np.clip(rng.beta(2.8, 2.0, 800), 0, 1) * 100
    b.ecdf(base, color="#9A9A9A", label="Baseline")
    b.ecdf(ours, color=pp.FOCAL, lw=1.6, label="Ours")
    b.set_xlabel("Per-problem score (%)")
    b.set_ylabel("Fraction of problems ≤ score")
    b.set_title("Ours shifts the whole distribution right")
    b.legend(loc="upper left")
    b.set_xlim(0, 100)
    pp.panel_letter(a, "a", dx=-0.4, dy=1.04)
    pp.panel_letter(b, "b", dx=-0.22, dy=1.04)
    return fig, 6.75


# ---------------------------------------------------------------- table
def table_tex():
    rows = ["Model A", "Model B", "Model C", "Model D", "Ours"]
    cols = ["Acc.", "F1", "ECE", "Acc.", "F1", "ECE"]
    mean = np.array([[71.2, 68.4, 6.1, 55.3, 51.0, 9.4],
                     [73.5, 70.1, 5.2, 57.8, 53.6, 8.8],
                     [74.0, 71.9, 4.8, 58.1, 55.2, 7.9],
                     [72.8, 69.7, 5.6, 59.4, 54.1, 8.1],
                     [76.3, 73.8, 3.9, 61.2, 57.5, 6.4]])
    std = rng.uniform(0.2, 0.9, mean.shape).round(1)
    return pp.booktabs_table(rows, cols, mean, std,
                             higher_better=[True, True, False] * 2,
                             highlight_row="Ours",
                             groups=[("In-distribution", 3), ("Out-of-distribution", 3)],
                             caption="Results over 5 seeds (mean $\\pm$ std). Best in "
                                     "\\textbf{bold}, second \\underline{underlined}.")


FIGURES = {"fig1_benchmark_bars": fig_benchmark,
           "fig2_win_rate_vs_human": fig_vs_human,
           "fig3_training_curves": fig_training,
           "fig4_conservation_grid": fig_conservation,
           "fig5_ablation_pareto": fig_ablation_pareto,
           "fig6_preference_ranking": fig_preference_ranking,
           "fig7_scaling_efficiency": fig_scaling_efficiency,
           "fig8_calibration_distributions": fig_calibration_distributions,
           "fig9_before_after": fig_before_after}

if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for stem, fn in FIGURES.items():
        fig, _ = fn()
        pp.save(fig, str(OUT / stem))
        plt.close(fig)
    (OUT / "table_results.tex").write_text(table_tex())
    print("wrote", sorted(p.name for p in OUT.iterdir()))

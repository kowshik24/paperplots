"""8. Model behaviour and evaluation."""
import matplotlib.pyplot as plt
import numpy as np

import paperplots as pp
from _registry import recipe


def _scores(seed, sep, n=600, pos_rate=0.5):
    rng = np.random.default_rng(seed)
    y = rng.random(n) < pos_rate
    s = rng.normal(0, 1, n) + sep * y
    return y, s


@recipe("ROC curve (with AUC)", aspect=0.95)
def roc(fig):
    ax = fig.subplots()
    for n, sep, c in [("Base-A", 1.0, pp.NEUTRAL), ("Ours", 2.0, pp.FOCAL)]:
        fpr, tpr, auc = pp.roc_curve(*_scores(0, sep))
        ax.plot(fpr, tpr, color=c, label=f"{n} (AUC {auc:.2f})", drawstyle="steps-post")
    ax.plot([0, 1], [0, 1], color=pp.NEUTRAL, lw=0.7, ls=":")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.01)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.legend(loc="lower right")


@recipe("Precision-recall curve (rare positives)", aspect=0.95)
def pr(fig):
    ax = fig.subplots()
    base = 0.05
    for n, sep, c in [("Base-A", 1.5, pp.NEUTRAL), ("Ours", 2.5, pp.FOCAL)]:
        rec, prec, ap = pp.pr_curve(*_scores(1, sep, n=4000, pos_rate=base))
        ax.plot(rec, prec, color=c, label=f"{n} (AP {ap:.2f})", drawstyle="steps-post")
    ax.axhline(base, color=pp.NEUTRAL, lw=0.7, ls=":")
    ax.text(0.02, base + 0.02, "chance = positive rate", ha="left", va="bottom",
            color=pp.NEUTRAL, fontsize=plt.rcParams["xtick.labelsize"])
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.01)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.legend(loc="upper right")


@recipe("Reliability diagram (with ECE)", aspect=0.95)
def reliability(fig):
    ax = fig.subplots()
    rng = np.random.default_rng(2)
    conf = rng.beta(5, 2, 3000)
    correct = rng.random(3000) < conf ** 1.4               # over-confident
    ece = pp.reliability_diagram(ax, conf, correct, n_bins=10)
    ax.set_xlabel("Confidence")
    ax.set_ylabel("Accuracy")


@recipe("Learning curve (score vs data size)")
def learning_curve(fig):
    ax = fig.subplots()
    n = np.array([100, 300, 1000, 3000, 10000, 30000])
    rng = np.random.default_rng(3)
    for name, a, c in [("Base-A", 0.9, pp.NEUTRAL), ("Ours", 1.25, pp.FOCAL)]:
        runs = 90 - 55 * (n / 100) ** (-0.25 * a) + rng.normal(0, 1, (5, len(n)))
        pp.line_with_band(ax, n, runs, name, c, band="std", focal=name == "Ours")
    ax.set_xscale("log")
    pp.k_axis(ax, "x")
    ax.set_xlabel("Training examples (log)")
    ax.set_ylabel("Accuracy (%)")
    pp.label_line_ends(ax, [l for l in ax.lines if l.get_label()[0] != "_"])


@recipe("Robustness curve (score vs corruption)")
def robustness(fig):
    ax = fig.subplots()
    sev = np.arange(0, 6)
    for name, drop, c, m in [("Base-A", 9, pp.NEUTRAL, "s"), ("Base-B", 7, "#E69F00", "^"),
                             ("Ours", 4, pp.FOCAL, "o")]:
        ax.plot(sev, 78 - drop * sev ** 0.9, marker=m, color=c, ms=3.5, label=name)
    ax.set_xticks(sev, ["clean", "1", "2", "3", "4", "5"])
    ax.set_xlabel("Corruption severity")
    ax.set_ylabel("Accuracy (%)")
    pp.label_line_ends(ax, ax.lines)


@recipe("Win rate / Elo with CI")
def win_rate_elo(fig):
    ax = fig.subplots()
    names = ["Ours", "Base-A", "Base-B", "Base-C", "Base-D"]
    elo = np.array([1251, 1238, 1207, 1190, 1150])
    half = np.array([9, 11, 8, 12, 10])
    pp.dot_ci(ax, names, elo, elo - half, elo + half, focal="Ours")
    ax.set_xlim(1130, 1272)
    ax.set_xlabel("Elo (95 % CI, bootstrap over battles)")


@recipe("Pairwise win matrix", aspect=0.9)
def pairwise_win(fig):
    ax = fig.subplots()
    names = ["Ours", "A", "B", "C", "D"]
    s = np.array([1.2, 0.9, 0.5, 0.3, 0.0])
    W = 100 / (1 + np.exp(-(s[:, None] - s[None]) * 2))
    np.fill_diagonal(W, np.nan)
    im, cb = pp.annotated_heatmap(ax, W, names, names, cmap="RdBu_r", center=50.0, fmt="{:.0f}")
    ax.set_xlabel("Opponent")
    ax.set_ylabel("Model (row wins % vs column)")
    cb.set_label("Win rate (%)")
    cb.set_ticks([10, 30, 50, 70, 90])


@recipe("Performance profile (Dolan-Moré)")
def performance_profile(fig):
    ax = fig.subplots()
    rng = np.random.default_rng(4)
    costs = rng.lognormal(0, 0.5, (60, 3)) * [1.3, 1.0, 0.8]
    costs[rng.random((60, 3)) < [0.15, 0.08, 0.03]] = np.inf      # failures
    taus = np.logspace(0, 1, 200)
    rho = pp.performance_profile(costs, taus)
    for r, n, c, ls in zip(rho, ["Base-A", "Base-B", "Ours"],
                           [pp.NEUTRAL, "#E69F00", pp.FOCAL], ["--", "-.", "-"]):
        ax.step(taus, r, where="post", color=c, ls=ls, label=n)
    ax.set_xscale("log")
    ax.set_xticks([1, 2, 4, 8], ["1", "2", "4", "8"])
    ax.xaxis.set_minor_formatter(plt.NullFormatter())
    ax.set_xlim(1, 10)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel(r"Within $\tau\times$ best cost (log scale)")
    ax.set_ylabel("Fraction of problems solved")
    ax.legend(loc="lower right")


@recipe("Critical difference diagram", width="full", aspect=0.34)
def critical_difference(fig):
    ax = fig.subplots()
    names = ["Ours", "Base-A", "Base-B", "Base-C", "Base-D", "Base-E"]
    rng = np.random.default_rng(5)
    scores = rng.normal([0.80, 0.78, 0.77, 0.74, 0.73, 0.70], 0.03, (20, 6))
    ranks, cd = pp.critical_difference(scores)
    k = len(names)
    ax.set_xlim(k + 0.3, 0.7)                      # rank 1 on the right
    ax.set_ylim(0, 1)
    ax.spines[["left", "bottom"]].set_visible(False)
    ax.xaxis.tick_top()
    ax.spines["top"].set_visible(True)
    ax.set_xticks(range(1, k + 1))
    ax.set_yticks([])
    ax.set_xlabel("Average rank (20 datasets)")
    ax.xaxis.set_label_position("top")
    order = np.argsort(ranks)
    fs = plt.rcParams["legend.fontsize"]
    # bars joining methods not significantly different (Nemenyi), stacked
    # just under the axis; the label rows start below the last bar
    cliques = []
    for a in range(k):
        grp = [order[b] for b in range(a, k) if ranks[order[b]] - ranks[order[a]] < cd]
        if len(grp) > 1 and not any(set(grp) <= set(c) for c in cliques):
            cliques.append(grp)
    for j, grp in enumerate(cliques):
        yb = 0.9 - 0.065 * j
        ax.plot([ranks[grp[0]] - 0.03, ranks[grp[-1]] + 0.03], [yb, yb], color=pp.TEXT, lw=2.2,
                solid_capstyle="butt", zorder=3)
    top = 0.9 - 0.065 * len(cliques) - 0.05
    for pos, i in enumerate(order):                # best half right, rest left
        right = pos < (k + 1) // 2
        y = top - 0.16 * (pos if right else pos - (k + 1) // 2)
        x_end = 0.75 if right else k + 0.25
        c = pp.FOCAL if names[i] == "Ours" else pp.TEXT
        ax.plot([ranks[i], ranks[i], x_end], [1, y, y], color=c, lw=0.7)
        ax.text(x_end + (-0.04 if right else 0.04), y, f"{names[i]} ({ranks[i]:.2f})",
                ha="left" if right else "right", va="center", color=c, fontsize=fs)
    ax.plot([k, k - cd], [0.06, 0.06], color=pp.TEXT, lw=0.8, marker="|", ms=4)
    ax.text(k - cd / 2, 0.1, f"CD = {cd:.2f}", ha="center", va="bottom", fontsize=fs)


@recipe("Pass@k curve")
def pass_at_k(fig):
    ax = fig.subplots()
    ks = np.array([1, 2, 4, 8, 16, 32, 64, 100])
    n = 200
    for name, rate, c in [("Base-A", 0.08, pp.NEUTRAL), ("Ours", 0.17, pp.FOCAL)]:
        rng = np.random.default_rng(6)
        per_problem = rng.beta(rate * 2, 2 - rate * 2, 164)       # per-problem difficulty
        correct = rng.binomial(n, per_problem)
        y = np.mean([pp.pass_at_k(n, c_, ks) for c_ in correct], axis=0) * 100
        ax.plot(ks, y, marker="o", ms=3, color=c, label=name)
    ax.set_xscale("log", base=2)
    ax.set_xticks(ks, [str(k) for k in ks])
    ax.set_xlabel("k (samples per problem)")
    ax.set_ylabel("pass@k (%)")
    ax.set_title(f"unbiased estimator, n = {n}", fontsize=plt.rcParams["legend.fontsize"])
    pp.label_line_ends(ax, ax.lines)


@recipe("Test-time compute curve")
def test_time_compute(fig):
    ax = fig.subplots()
    tok = np.logspace(2.5, 4.5, 9)
    for name, a, cap, c in [("Base-A", 9, 55, pp.NEUTRAL), ("Ours", 13, 78, pp.FOCAL)]:
        acc = np.minimum(cap, 20 + a * np.log10(tok / 300) * 2.2)
        ax.plot(tok, acc, marker="o", ms=3, color=c, label=name)
    ax.set_xscale("log")
    pp.k_axis(ax, "x")
    ax.set_xlabel("Thinking tokens per problem (log)")
    ax.set_ylabel("Accuracy (%)")
    pp.label_line_ends(ax, ax.lines)

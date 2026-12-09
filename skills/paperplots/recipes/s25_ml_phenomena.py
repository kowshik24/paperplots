"""25. Plots unique to ML papers: double descent, grokking, emergence,
needle-in-a-haystack, long-context perplexity, token surprisal, RLHF
frontiers and over-optimisation, LR finder, gradient spikes, spectra,
mode connectivity, dataset cartography, annotator agreement, compute
trends, benchmark saturation, SAE feature cards, superposition."""
import matplotlib.pyplot as plt
import numpy as np

import paperplots as pp
from _registry import recipe

FS = lambda: plt.rcParams["legend.fontsize"]  # noqa: E731


def _log_ticks(ax, axis, ticks, labels):
    getattr(ax, f"set_{axis}ticks")(ticks, labels)
    getattr(ax, f"{axis}axis").set_minor_formatter(plt.NullFormatter())


@recipe("Double descent (test error vs model size)")
def double_descent(fig):
    ax = fig.subplots()
    w = np.geomspace(1, 1000, 200)
    thr = 40                                                    # interpolation threshold
    test = 0.32 * np.exp(-w / 15) + 0.55 * np.exp(-np.log(w / thr) ** 2 / 0.15) + 0.14 \
        - 0.04 * np.clip(np.log10(w / thr), 0, None)
    train = np.clip(0.3 * (1 - w / thr), 0, None) + 0.002
    ax.semilogx(w, 100 * test, color=pp.FOCAL, label="test")
    ax.semilogx(w, 100 * train, color=pp.NEUTRAL, label="train")
    ax.axvline(thr, color=pp.TEXT, lw=0.6, ls=":")
    ax.text(thr * 1.3, 71, "interpolation\nthreshold", fontsize=FS(), va="top")
    _log_ticks(ax, "x", [1, 10, 100, 1000], ["1", "10", "100", "1000"])
    ax.set_ylim(0, 75)
    ax.set_xlabel("Model width (ResNet-18 k)")
    ax.set_ylabel("Error (%)")
    ax.legend(loc="upper right")


@recipe("Grokking (late jump in validation accuracy)")
def grokking_curve(fig):
    ax = fig.subplots()
    s = np.geomspace(10, 1e6, 300)
    sig = lambda c, k: 1 / (1 + np.exp(-k * (np.log10(s) - c)))  # noqa: E731
    noise = np.random.default_rng(0).normal(0, 0.012, s.size)
    train = 1 + 99 * sig(2.6, 6) + noise * 20
    val = 1 + 98 * sig(5.0, 7) + noise * 30
    ax.semilogx(s, np.clip(train, 0, 100), color=pp.NEUTRAL, label="train")
    ax.semilogx(s, np.clip(val, 0, 100), color=pp.FOCAL, label="validation")
    ax.annotate("", (1e5, 50), (8e2, 50), arrowprops=dict(arrowstyle="<->", color=pp.TEXT, lw=0.6))
    ax.text(9e3, 53, "~100× more steps", ha="center", va="bottom", fontsize=FS())
    _log_ticks(ax, "x", [1e1, 1e2, 1e3, 1e4, 1e5, 1e6],
               ["$10^1$", "$10^2$", "$10^3$", "$10^4$", "$10^5$", "$10^6$"])
    ax.set_ylim(0, 102)
    ax.set_xlabel("Optimisation steps")
    ax.set_ylabel("Accuracy (%)")
    ax.legend(loc="center left")


@recipe("Emergence (score vs scale, with chance line)")
def emergence(fig):
    ax = fig.subplots()
    c = np.geomspace(1e20, 1e25, 9)
    lc = np.log10(c)
    for name, mid, top, col in [("3-digit addition", 22.4, 80, pp.FOCAL),
                                ("Word unscramble", 23.2, 55, "#E69F00"),
                                ("Persian QA", 23.9, 40, "#009E73")]:
        y = 2 + top / (1 + np.exp(-4 * (lc - mid)))
        ax.semilogx(c, y, color=col, marker="o", ms=3, label=name)
    ax.axhline(2, color=pp.NEUTRAL, lw=0.7, ls="--")
    ax.text(9e24, 4, "random chance", fontsize=FS(), color=pp.NEUTRAL, ha="right")
    _log_ticks(ax, "x", [1e20, 1e21, 1e22, 1e23, 1e24, 1e25],
               ["$10^{20}$", "$10^{21}$", "$10^{22}$", "$10^{23}$", "$10^{24}$", "$10^{25}$"])
    ax.set_ylim(0, 90)
    ax.set_xlabel("Training compute (FLOPs)")
    ax.set_ylabel("Exact match (%)")
    ax.legend(loc="upper left")


@recipe("Needle-in-a-haystack (context length × depth)", width="full", aspect=0.3)
def needle_haystack(fig):
    ax = fig.subplots()
    L = np.array([1, 2, 4, 8, 16, 32, 48, 64, 96, 128])
    d = np.linspace(0, 100, 11)
    rng = np.random.default_rng(3)
    D, LL = np.meshgrid(d, L, indexing="ij")
    mid = np.exp(-((D - 55) / 22) ** 2)                         # lost in the middle
    acc = 100 - 70 * mid * np.clip((np.log2(LL) - 4) / 3, 0, 1) - rng.uniform(0, 4, D.shape)
    acc = np.clip(acc, 0, 100)
    m = ax.imshow(acc, cmap="viridis", vmin=0, vmax=100, aspect="auto")
    ax.set_xticks(range(len(L)), [f"{v}k" for v in L])
    ax.set_yticks(range(0, 11, 2), [f"{v:.0f}" for v in d[::2]])
    ax.set_xlabel("Context length (tokens)")
    ax.set_ylabel("Needle depth (%)")
    cb = fig.colorbar(m, ax=ax, fraction=0.025, pad=0.01)
    cb.set_label("Retrieval acc. (%)")
    cb.outline.set_visible(False)


@recipe("Perplexity vs context position (length extrapolation)")
def ppl_context(fig):
    ax = fig.subplots()
    pos = np.geomspace(64, 32768, 120)
    base = 9 * (pos / 64) ** -0.08
    for name, blow, col in [("RoPE", True, pp.NEUTRAL), ("Ours", False, pp.FOCAL)]:
        y = base * (1 + (np.clip(pos / 4096, 1, None) - 1) ** 1.5 * 0.6 if blow else 1)
        ax.semilogx(pos, y, color=col, label=name)
    ax.axvline(4096, color=pp.TEXT, lw=0.6, ls=":")
    ax.text(4096 * 0.9, 17.5, "train length", ha="right", va="top", fontsize=FS())
    _log_ticks(ax, "x", [64, 512, 4096, 32768], ["64", "512", "4k", "32k"])
    ax.set_ylim(0, 18)
    ax.set_xlabel("Token position")
    ax.set_ylabel("Perplexity")
    ax.legend(loc="upper left")


@recipe("Token surprisal strip (where the model is unsure)", width="full", aspect=0.26)
def token_strip(fig):
    ax = fig.subplots()
    toks = ["The", "Eiffel", "Tower", "was", "completed", "in", "1889", "and", "designed",
            "by", "Gustave", "Klimt", "for", "the", "World", "Fair"]
    bits = np.array([2.1, 6.0, 0.3, 1.2, 3.1, 0.6, 2.4, 1.0, 2.2, 0.4, 3.5, 9.8, 2.0, 0.5, 3.0, 0.8])
    assert len(bits) == len(toks)
    x = np.arange(len(toks))
    cols = ["#D55E00" if t == "Klimt" else pp.lighten(pp.FOCAL, 0.25) for t in toks]
    ax.bar(x, bits, color=cols, width=0.75, lw=0)
    ax.set_xticks(x, toks, rotation=50, ha="right", rotation_mode="anchor")
    ax.tick_params(axis="x", length=0)
    ax.set_ylabel("Surprisal (bits)")
    ax.set_ylim(0, 11)
    ax.annotate("factual error: 9.8 bits", (11, 9.8), xytext=(14, -4), textcoords="offset points",
                fontsize=FS(), color="#D55E00", va="top")


@recipe("Reward vs KL frontier (RLHF)")
def reward_kl(fig):
    ax = fig.subplots()
    n = 2.0 ** np.arange(0, 11)
    kl_bon = np.log(n) - (n - 1) / n                             # analytic KL of best-of-n
    ax.plot(kl_bon, 1.1 * np.sqrt(kl_bon), color=pp.NEUTRAL, marker="o", ms=2.5, label="best-of-n")
    kl = np.linspace(0, 8, 50)
    ax.plot(kl, 1.35 * np.sqrt(kl) - 0.03 * kl ** 1.6, color="#E69F00", label="PPO")
    ax.plot(kl, 1.55 * np.sqrt(kl) - 0.02 * kl ** 1.6, color=pp.FOCAL, label="Ours")
    ax.set_xlim(0, 8)
    ax.set_ylim(0, 3.6)
    ax.set_xlabel("KL from reference policy (nats)")
    ax.set_ylabel("Gold reward")
    ax.legend(loc="lower right")
    ax.set_title("up-left is better: more reward per nat", fontsize=FS(), loc="left")


@recipe("Reward over-optimisation (proxy vs gold)")
def reward_curve(fig):
    ax = fig.subplots()
    rng = np.random.default_rng(5)
    steps = np.linspace(0, 10, 100)
    proxy = 2.5 * (1 - np.exp(-steps / 2.5)) + steps * 0.05
    gold = 1.6 * (1 - np.exp(-steps / 2)) - 0.012 * steps ** 2
    for y, col, name in ((proxy, pp.NEUTRAL, "proxy reward (optimised)"), (gold, pp.FOCAL, "gold reward")):
        runs = y + rng.normal(0, 0.05, (5, steps.size)).cumsum(1) * 0.15
        lo, hi = np.percentile(runs, [10, 90], 0)
        ax.fill_between(steps, lo, hi, color=col, alpha=0.2, lw=0)
        ax.plot(steps, runs.mean(0), color=col, label=name)
    k = np.argmax(gold)
    ax.axvline(steps[k], color=pp.TEXT, lw=0.6, ls=":")
    ax.text(steps[k] + 0.15, 0.1, "early stop", fontsize=FS())
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 3.5)
    ax.set_xlabel("PPO steps (k)")
    ax.set_ylabel("Reward")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1), ncols=2)


@recipe("LR range test (loss vs learning rate)")
def lr_finder(fig):
    ax = fig.subplots()
    lr = np.geomspace(1e-6, 1, 300)
    rng = np.random.default_rng(6)
    loss = 2.3 - 1.4 / (1 + np.exp(-2.2 * (np.log10(lr) + 3.6))) + 3 * np.clip(np.log10(lr) + 1.2, 0, None) ** 2
    loss = loss + rng.normal(0, 0.03, lr.size)
    sm = np.convolve(loss, np.ones(9) / 9, "same")
    ax.semilogx(lr, loss, color=pp.GRID, lw=0.8)
    ax.semilogx(lr[5:-5], sm[5:-5], color=pp.TEXT, lw=1.2)
    g = np.gradient(sm[5:-5], np.log10(lr[5:-5]))
    k = np.argmin(g) + 5
    ax.plot(lr[k], sm[k], "o", color=pp.FOCAL, ms=5)
    ax.annotate(f"steepest: {lr[k]:.0e}", (lr[k], sm[k]), xytext=(-60, -22), textcoords="offset points",
                fontsize=FS(), color=pp.FOCAL, arrowprops=dict(arrowstyle="-", color=pp.FOCAL, lw=0.6))
    _log_ticks(ax, "x", [1e-6, 1e-4, 1e-2, 1], ["$10^{-6}$", "$10^{-4}$", "$10^{-2}$", "1"])
    ax.set_ylim(0.6, 3.2)
    ax.set_xlim(1e-6, 1)
    ax.set_xlabel("Learning rate (log)")
    ax.set_ylabel("Training loss")


@recipe("Loss + gradient norm (spikes and clipping)", aspect=0.9)
def grad_norm(fig):
    a, b = fig.subplots(2, 1, sharex=True, gridspec_kw=dict(hspace=0.12, height_ratios=[1.2, 1]))
    rng = np.random.default_rng(7)
    s = np.arange(0, 20000, 20)
    loss = 2.2 + 3 * np.exp(-s / 2500) + rng.normal(0, 0.03, s.size)
    gn = 0.4 + 2 * np.exp(-s / 1500) + rng.gamma(2, 0.05, s.size)
    for k in (6200, 13800):                                     # instability events
        i = s.searchsorted(k)
        gn[i:i + 3] *= [25, 8, 3]
        loss[i:i + 40] += 0.8 * np.exp(-np.arange(40) / 10)
    a.plot(s / 1000, loss, color=pp.TEXT, lw=0.8)
    a.set_ylabel("Loss")
    a.set_ylim(2, 5.5)
    b.semilogy(s / 1000, gn, color=pp.FOCAL, lw=0.7)
    b.axhline(1.0, color="#D55E00", lw=0.7, ls="--")
    b.text(19.8, 1.15, "clip at 1.0", ha="right", va="bottom", fontsize=FS(), color="#D55E00")
    _log_ticks(b, "y", [0.1, 1, 10], ["0.1", "1", "10"])
    b.set_ylabel("Grad norm")
    b.set_xlabel("Step (k)")
    b.set_xlim(0, 20)
    for k in (6.2, 13.8):
        for ax in (a, b):
            ax.axvline(k, color=pp.NEUTRAL, lw=0.5, ls=":", zorder=0)


@recipe("Eigenvalue spectrum vs Marchenko–Pastur")
def eigen_spectrum(fig):
    ax = fig.subplots()
    rng = np.random.default_rng(8)
    n, p = 2000, 500
    q = p / n
    W = rng.normal(0, 1, (n, p))
    W[:, :6] *= np.sqrt(1 + np.array([9.0, 6.8, 4.8, 3.6, 2.9, 2.3]))   # learned directions
    ev = np.linalg.eigvalsh(W.T @ W / n)
    lo, hi = (1 - np.sqrt(q)) ** 2, (1 + np.sqrt(q)) ** 2
    x = np.linspace(lo, hi, 300)
    mp = np.sqrt((hi - x) * (x - lo)) / (2 * np.pi * q * x)
    ax.hist(ev[ev <= hi * 1.05], bins=40, density=True, color=pp.lighten(pp.FOCAL, 0.45), lw=0,
            label="empirical eigenvalues")
    ax.plot(x, mp, color=pp.TEXT, lw=1.2, label="Marchenko–Pastur (random)")
    out = ev[ev > hi * 1.05]
    ax.plot(out, np.full_like(out, 0.05), "v", color="#D55E00", ms=5, label=f"{out.size} outliers (learned)")
    ax.set_xscale("log")
    _log_ticks(ax, "x", [0.25, 1, 4, 16], ["0.25", "1", "4", "16"])
    ax.set_xlim(0.2, max(out.max() * 1.4, 4))
    ax.set_xlabel(r"Eigenvalue of $W^\top W / n$ (log)")
    ax.set_ylabel("Density")
    ax.legend(loc="upper right")


@recipe("Mode connectivity (loss along a path)")
def mode_connectivity(fig):
    ax = fig.subplots()
    t = np.linspace(0, 1, 101)
    lin = 0.12 + 1.6 * np.sin(np.pi * t) ** 2 * 0.8
    curve = 0.12 + 0.06 * np.sin(np.pi * t) ** 2
    ax.plot(t, lin, color=pp.NEUTRAL, label="linear interpolation")
    ax.plot(t, curve, color=pp.FOCAL, label="learned Bézier curve")
    ax.plot([0, 1], [0.12, 0.12], "o", color=pp.TEXT, ms=4)
    ax.text(0, 0.02, r"$\theta_A$", ha="center", va="top", fontsize=FS())
    ax.text(1, 0.02, r"$\theta_B$", ha="center", va="top", fontsize=FS())
    ax.annotate(f"barrier {lin.max() - 0.12:.2f}", (0.5, lin.max()), xytext=(0.78, 1.45),
                fontsize=FS(), va="center", arrowprops=dict(arrowstyle="-", color=pp.TEXT, lw=0.6))
    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(-0.12, 1.6)
    ax.set_yticks([0, 0.5, 1, 1.5])
    ax.set_xlabel("Position along path t")
    ax.set_ylabel("Train loss")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1), ncols=2)


@recipe("Dataset cartography (data map)", aspect=0.9)
def data_map(fig):
    ax = fig.subplots()
    rng = np.random.default_rng(9)
    easy = np.c_[rng.uniform(0.02, 0.18, 500), rng.uniform(0.75, 0.98, 500)]
    amb = np.c_[rng.uniform(0.25, 0.45, 300), rng.uniform(0.35, 0.7, 300)]
    hard = np.c_[rng.uniform(0.02, 0.2, 120), rng.uniform(0.03, 0.3, 120)]
    P = np.vstack([easy, amb, hard])
    correct = np.clip(P[:, 1] + rng.normal(0, 0.08, len(P)), 0, 1)
    sc = ax.scatter(P[:, 0], P[:, 1], c=correct, cmap="viridis", s=4, lw=0, vmin=0, vmax=1)
    fs = FS()
    ax.text(0.2, 0.93, "easy-to-learn", fontsize=fs)
    ax.text(0.47, 0.55, "ambiguous", fontsize=fs)
    ax.text(0.22, 0.12, "hard-to-learn\n(often mislabelled)", fontsize=fs)
    ax.set_xlim(0, 0.55)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Variability (std of gold-label prob.)")
    ax.set_ylabel("Confidence (mean gold-label prob.)")
    cb = fig.colorbar(sc, ax=ax, fraction=0.05, pad=0.02)
    cb.set_label("Correctness")
    cb.outline.set_visible(False)


@recipe("Annotator agreement matrix (Cohen's kappa)", aspect=0.9)
def agreement_matrix(fig):
    ax = fig.subplots()
    names = ["A1", "A2", "A3", "A4", "A5", "GPT-judge"]
    K = np.array([[1, .72, .68, .70, .41, .63], [.72, 1, .74, .69, .44, .66], [.68, .74, 1, .71, .39, .61],
                  [.70, .69, .71, 1, .42, .64], [.41, .44, .39, .42, 1, .37], [.63, .66, .61, .64, .37, 1]])
    M = np.where(np.tril(np.ones_like(K), -1) > 0, K, np.nan)    # each pair once
    m = ax.imshow(M, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(names)):
        for j in range(i):
            ax.text(j, i, f"{K[i, j]:.2f}", ha="center", va="center", fontsize=FS(),
                    color="white" if K[i, j] > 0.6 else pp.TEXT)
    ax.set_xticks(range(len(names) - 1), names[:-1])
    ax.set_yticks(range(1, len(names)), names[1:])
    ax.set_xlim(-0.5, len(names) - 1.5)
    ax.set_ylim(len(names) - 0.5, 0.5)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.tick_params(length=0)
    ax.set_title("A5 disagrees with everyone: check guidelines", fontsize=FS(), loc="left")
    cb = fig.colorbar(m, ax=ax, fraction=0.046, pad=0.03)
    cb.set_label(r"Cohen's $\kappa$")
    cb.outline.set_visible(False)


@recipe("Training compute over time (log FLOPs vs year)")
def compute_years(fig):
    ax = fig.subplots()
    rng = np.random.default_rng(10)
    yr = np.sort(rng.uniform(2012, 2025, 70))
    logf = 17.5 + (yr - 2012) * 0.6 + rng.normal(0, 0.6, yr.size)   # doubling ~6 months
    ax.scatter(yr, 10 ** logf, s=8, color=pp.NEUTRAL, lw=0)
    b, a = np.polyfit(yr, logf, 1)
    xx = np.array([2012, 2025])
    ax.semilogy(xx, 10 ** (a + b * xx), color=pp.FOCAL, lw=1.4)
    months = 12 * np.log10(2) / b
    ax.text(2013, 10 ** 25, f"doubling every {months:.0f} months", color=pp.FOCAL, fontsize=FS())
    _log_ticks(ax, "y", [1e17, 1e20, 1e23, 1e26], ["$10^{17}$", "$10^{20}$", "$10^{23}$", "$10^{26}$"])
    ax.set_xlim(2011.5, 2025.5)
    ax.set_xticks([2012, 2016, 2020, 2024])
    ax.set_xlabel("Publication year")
    ax.set_ylabel("Training compute (FLOPs)")
    ax.set_title("illustrative points", fontsize=FS(), loc="left")


@recipe("Benchmark saturation timeline", width="full", aspect=0.3)
def benchmark_saturation(fig):
    ax = fig.subplots()
    yrs = np.linspace(2015, 2025, 200)
    for name, start, speed, col in [("Bench-A", 2016, 1.2, pp.NEUTRAL), ("Bench-B", 2018.5, 1.8, "#E69F00"),
                                    ("Bench-C", 2020, 2.2, "#009E73"), ("Bench-D", 2023, 3.0, pp.FOCAL)]:
        m = yrs >= start
        y = 100 / (1 + np.exp(-speed * (yrs[m] - start - 1.8)))
        y = -100 + 100 * (y - y[0]) / (100 - y[0]) * 1.08
        ax.plot(yrs[m], np.clip(y, -100, 8), color=col, lw=1.4)
        ax.text(start, -97, name, color=col, fontsize=FS(), ha="left", va="bottom", rotation=90)
    ax.axhline(0, color=pp.TEXT, lw=0.8, ls="--")
    ax.text(2015.1, 2, "human baseline", fontsize=FS(), va="bottom")
    ax.set_xlim(2015, 2025)
    ax.set_ylim(-100, 15)
    ax.set_yticks([-100, -50, 0])
    ax.set_xlabel("Year")
    ax.set_ylabel("Best model vs human\n(normalised, %)")
    ax.set_title("each new benchmark is saturated faster", fontsize=FS(), loc="left")


@recipe("SAE feature card (activations, top examples, logits)", width="full", aspect=0.42)
def sae_dashboard(fig):
    fig.set_layout_engine("none")                     # fixed grid: text panel has no data limits
    gs = fig.add_gridspec(2, 2, width_ratios=[1, 2.2], wspace=0.25, hspace=0.75,
                          left=0.07, right=1.0, bottom=0.14, top=0.9)
    h, ex, lg = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[:, 1]), fig.add_subplot(gs[1, 0])
    rng = np.random.default_rng(11)
    acts = np.r_[rng.exponential(0.6, 3000), rng.normal(6, 1.2, 150)]
    h.hist(acts[acts > 0.05], bins=40, color=pp.FOCAL, lw=0, log=True)
    h.set_xlabel("Activation")
    h.set_ylabel("Count (log)")
    h.set_title("Feature 2871: legal citations", fontsize=FS(), loc="left")
    toks = ["v.", "U.S.", "F.3d", "§", "Cir."]
    vals = [1.9, 1.6, 1.4, 1.1, 0.9]
    lg.barh(range(5)[::-1], vals, color="#009E73", height=0.6, lw=0)
    lg.set_yticks(range(5)[::-1], toks)
    lg.tick_params(axis="y", length=0)
    lg.set_xlabel("Logit boost")
    lg.set_xlim(0, 2.2)
    rows = [("Brown", "v.", "Board of Education", 8.1), ("see 410", "U.S.", "113 (1973)", 7.4),
            ("cited in 92", "F.3d", "1185 (9th", 6.9), ("under 42 U.S.C.", "§", "1983 the", 6.2),
            ("(2d", "Cir.", "2004) held", 5.8), ("Miranda", "v.", "Arizona, 384", 5.5)]
    fs = FS()
    for i, (left, tok, right, a) in enumerate(rows):
        y = 1 - (i + 0.6) / len(rows)
        ex.text(0.34, y, left, ha="right", va="center", fontsize=fs, color=pp.NEUTRAL)
        ex.text(0.40, y, tok, ha="center", va="center", fontsize=fs,
                bbox=dict(fc=pp.lighten(pp.FOCAL, 1 - a / 9), ec="none", pad=1.2))
        ex.text(0.46, y, right, ha="left", va="center", fontsize=fs, color=pp.NEUTRAL)
        ex.text(1.0, y, f"{a:.1f}", ha="right", va="center", fontsize=fs)
    ex.text(0.12, 1.0, "Top activating contexts", fontsize=fs, va="bottom")
    ex.text(1.0, 1.0, "act.", fontsize=fs, va="bottom", ha="right")
    ex.set_xlim(0, 1)
    ex.set_ylim(0, 1)
    ex.axis("off")


@recipe("Superposition toy model (features in 2-D)", width="full", aspect=0.41)
def superposition(fig):
    axes = fig.subplots(1, 3)
    imp = 0.7 ** np.arange(5)
    cols = plt.get_cmap("viridis")(np.linspace(0.05, 0.85, 5))
    configs = [("sparsity 0\n2 features, orthogonal", [0, 90], [1, 1]),
               ("sparsity 0.7\n4 features, antipodal pairs", [0, 180, 90, 270], [1, 1, 0.9, 0.9]),
               ("sparsity 0.9\n5 features, pentagon", [90 + 72 * k for k in range(5)], [1] * 5)]
    for ax, (title, angs, norms) in zip(axes, configs):
        for k, (a, r) in enumerate(zip(angs, norms)):
            v = r * np.array([np.cos(np.radians(a)), np.sin(np.radians(a))])
            ax.annotate("", v, (0, 0), arrowprops=dict(arrowstyle="-|>", color=cols[k], lw=1.6))
        ax.add_patch(plt.Circle((0, 0), 1, fill=False, color=pp.GRID, lw=0.6))
        ax.set_xlim(-1.25, 1.25)
        ax.set_ylim(-1.25, 1.25)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title(title, fontsize=FS())
    fig.legend(handles=[plt.Line2D([], [], color=c, lw=1.6, label=f"f{k + 1} ({i:.2f})")
                        for k, (c, i) in enumerate(zip(cols, imp))],
               ncols=5, loc="outside lower center", handlelength=1.2,
               title="feature (importance)", title_fontsize=FS())

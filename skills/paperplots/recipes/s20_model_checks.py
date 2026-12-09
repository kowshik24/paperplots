"""20. Statistics and model checks: regression diagnostics, interaction,
PDP/ICE, SHAP, lift, DET, decision curve, clustering, MCMC, funnel plot."""
from statistics import NormalDist

import matplotlib.pyplot as plt
import numpy as np

import paperplots as pp
from _registry import recipe

FS = lambda: plt.rcParams["legend.fontsize"]  # noqa: E731


def _ols(seed=0, n=80):
    rng = np.random.default_rng(seed)
    x = rng.uniform(0, 10, n)
    y = 2 + 0.8 * x + 0.04 * x ** 2 + rng.normal(0, 1 + 0.12 * x, n)
    x[5], y[5] = 14.0, 9.0                                   # one high-leverage point
    X = np.c_[np.ones(n), x]
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    fit = X @ beta
    res = y - fit
    h = np.diag(X @ np.linalg.inv(X.T @ X) @ X.T)
    s = np.sqrt(res @ res / (n - 2))
    r = res / (s * np.sqrt(1 - h))                           # standardised residuals
    cook = r ** 2 / 2 * h / (1 - h)
    return fit, res, h, r, cook


def _smooth(x, y, frac=0.3):
    """Moving-average trend through a scatter (a light LOWESS stand-in)."""
    o = np.argsort(x)
    k = max(3, int(frac * len(x)))
    ys = np.convolve(y[o], np.ones(k) / k, "valid")
    return x[o][k // 2: k // 2 + len(ys)], ys


@recipe("Regression diagnostics (residuals, leverage, Cook's)", width="full", aspect=0.32)
def regression_diagnostics(fig):
    a, b, c = fig.subplots(1, 3)
    fit, res, h, r, cook = _ols()
    a.scatter(fit, res, s=8, color=pp.NEUTRAL, lw=0)
    a.plot(*_smooth(fit, res), color=pp.FOCAL, lw=1.2)
    a.axhline(0, color=pp.TEXT, lw=0.6, ls="--")
    a.set_xlabel("Fitted value")
    a.set_ylabel("Residual")
    a.set_title("curvature: missing x² term", fontsize=FS(), loc="left")
    b.scatter(h, r, s=8, color=pp.NEUTRAL, lw=0)
    hh = np.linspace(0.005, h.max() * 1.15, 200)
    for D in (0.5, 1.0):                                     # Cook's distance contours
        rr = np.sqrt(D * 2 * (1 - hh) / hh)
        b.plot(hh, rr, color="#D55E00", lw=0.6, ls=":")
        b.plot(hh, -rr, color="#D55E00", lw=0.6, ls=":")
    b.set_ylim(min(-4, r.min() - 0.5), max(4, r.max() + 0.5))
    b.set_xlim(0, hh.max())
    top = np.argmax(cook)
    b.scatter(h[top], r[top], s=14, color="#D55E00", lw=0, zorder=3)
    b.set_xlabel("Leverage")
    b.set_ylabel("Std. residual")
    b.set_title("dotted: Cook's D = 0.5, 1", fontsize=FS(), loc="left")
    i = np.arange(len(cook))
    c.vlines(i, 0, cook, color=pp.NEUTRAL, lw=0.8)
    c.vlines(top, 0, cook[top], color="#D55E00", lw=1.2)
    c.annotate(f"obs. {top}", (top, cook[top]), xytext=(6, -2), textcoords="offset points",
               fontsize=FS(), color="#D55E00", va="top")
    c.axhline(4 / len(cook), color=pp.TEXT, lw=0.6, ls="--")
    c.set_xlabel("Observation")
    c.set_ylabel("Cook's distance")
    c.set_title("dashed: 4/n", fontsize=FS(), loc="left")


@recipe("Interaction plot (factor combinations)")
def interaction(fig):
    ax = fig.subplots()
    sizes = ["1B", "7B", "70B"]
    x = np.arange(3)
    for name, m, c, mk in [("zero-shot", [41, 52, 66], pp.NEUTRAL, "s"),
                           ("chain-of-thought", [38, 58, 79], pp.FOCAL, "o")]:
        ax.errorbar(x, m, yerr=[2.0, 1.8, 1.6], color=c, marker=mk, ms=4, capsize=2, lw=1.4,
                    label=name)
    ax.set_xticks(x, sizes)
    ax.set_xlim(-0.3, 2.3)
    ax.set_xlabel("Model size")
    ax.set_ylabel("Accuracy (%)")
    ax.legend(loc="upper left")
    ax.set_title("lines cross: CoT hurts small models (mean ± s.e., 3 seeds)", fontsize=FS(),
                 loc="left")


@recipe("Partial dependence + ICE")
def pdp_ice(fig):
    ax = fig.subplots()
    rng = np.random.default_rng(2)
    g = np.linspace(0, 1, 60)
    off = rng.normal(0, 0.08, 60)
    slope = rng.normal(1, 0.35, 60)
    ice = 0.2 + off[:, None] + 0.5 * slope[:, None] * (1 / (1 + np.exp(-12 * (g - 0.45))))[None]
    ax.plot(g, ice.T, color=pp.NEUTRAL, lw=0.4, alpha=0.5)
    ax.plot(g, ice.mean(0), color=pp.FOCAL, lw=2, label="partial dependence (mean)")
    ax.plot([], [], color=pp.NEUTRAL, lw=0.6, label="one line per example (ICE)")
    xs = rng.beta(2, 3, 200)
    ax.plot(xs, np.full_like(xs, ax.get_ylim()[0]), "|", color=pp.TEXT, ms=4, mew=0.4)
    ax.set_xlabel("Retrieval score (feature value)")
    ax.set_ylabel("Predicted P(correct)")
    ax.legend(loc="upper left")


def _shap(seed=4, n=400):
    rng = np.random.default_rng(seed)
    feats = ["Context length", "Retrieval score", "Question type", "Num. entities", "Doc. age",
             "Lexical overlap"]
    X = rng.uniform(0, 1, (n, len(feats)))
    w = np.array([-0.9, 1.4, 0.5, -0.4, -0.2, 0.3])
    S = (X - 0.5) * w + rng.normal(0, 0.05, X.shape)
    return feats, X, S


@recipe("SHAP summary (beeswarm)", aspect=0.85)
def shap_beeswarm(fig):
    ax = fig.subplots()
    feats, X, S = _shap()
    order = np.argsort(np.abs(S).mean(0))
    rng = np.random.default_rng(0)
    for row, j in enumerate(order):
        v = S[:, j]
        hist, edges = np.histogram(v, bins=40)
        dens = hist[np.clip(np.digitize(v, edges) - 1, 0, 39)] / hist.max()
        yj = row + rng.uniform(-1, 1, v.size) * 0.38 * dens       # spread by local density
        sc = ax.scatter(v, yj, c=X[:, j], cmap="coolwarm", s=3, lw=0, vmin=0, vmax=1,
                        rasterized=True)
    ax.axvline(0, color=pp.TEXT, lw=0.6)
    ax.set_yticks(range(len(order)), [feats[j] for j in order])
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("SHAP value (effect on log-odds)")
    cb = fig.colorbar(sc, ax=ax, fraction=0.05, pad=0.02, ticks=[0, 1])
    cb.ax.set_yticklabels(["low", "high"])
    cb.set_label("Feature value")
    cb.outline.set_visible(False)


@recipe("SHAP waterfall (one prediction explained)", aspect=0.85)
def shap_waterfall(fig):
    ax = fig.subplots()
    base = -0.35
    contrib = [("Retrieval score = 0.91", 0.62), ("Context length = 12k", -0.41),
               ("Question type = multi-hop", 0.23), ("Lexical overlap = 0.44", 0.11),
               ("Num. entities = 7", -0.09), ("3 other features", 0.04)]
    y = np.arange(len(contrib))[::-1]
    level = base
    for yi, (name, v) in zip(y, contrib):
        c = "#D55E00" if v > 0 else pp.FOCAL
        ax.barh(yi, v, left=level, height=0.6, color=c, lw=0)
        ax.text(level + v + (0.02 if v > 0 else -0.02), yi, f"{v:+.2f}".replace("-", "−"),
                va="center", ha="left" if v > 0 else "right", fontsize=FS(), color=c)
        if yi > 0:                                    # connector to the next bar
            ax.vlines(level + v, yi - 0.7, yi - 0.3, color=pp.NEUTRAL, lw=0.6)
        level += v
    ax.set_yticks(y, [c[0] for c in contrib])
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(-0.75, 0.75)
    ax.set_xlabel("Log-odds of a correct answer")
    ax.set_title(f"from E[f(x)] = {base:.2f} to f(x) = {level:.2f}".replace("-", "−"),
                 fontsize=FS(), loc="left")


@recipe("SHAP dependence (feature vs effect)")
def shap_dependence(fig):
    ax = fig.subplots()
    feats, X, S = _shap()
    S[:, 1] += 0.4 * (X[:, 1] - 0.5) * (X[:, 0] < 0.4)              # interaction with length
    sc = ax.scatter(X[:, 1], S[:, 1], c=X[:, 0], cmap="coolwarm", s=6, lw=0)
    ax.axhline(0, color=pp.TEXT, lw=0.6)
    ax.set_xlabel("Retrieval score")
    ax.set_ylabel("SHAP value for retrieval score")
    cb = fig.colorbar(sc, ax=ax, fraction=0.05, pad=0.02)
    cb.set_label("Context length (scaled)")
    cb.outline.set_visible(False)


def _scores(seed=6, n=2000, prev=0.2, sep=1.2):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < prev).astype(int)
    return y, rng.normal(sep * y, 1)


@recipe("Cumulative gains chart (lift)")
def lift_gain(fig):
    ax = fig.subplots()
    for name, sep, c in [("Base-A", 0.8, pp.NEUTRAL), ("Ours", 1.6, pp.FOCAL)]:
        y, s = _scores(sep=sep)
        o = np.argsort(-s)
        gain = np.r_[0, np.cumsum(y[o]) / y.sum()]
        frac = np.linspace(0, 1, len(gain))
        ax.plot(100 * frac, 100 * gain, color=c, label=name)
    p = y.mean()
    ax.plot([0, 100 * p, 100], [0, 100, 100], color=pp.TEXT, lw=0.7, ls="--", label="perfect")
    ax.plot([0, 100], [0, 100], color=pp.NEUTRAL, lw=0.7, ls=":", label="random")
    ax.set_xlabel("Examples flagged, ranked by score (%)")
    ax.set_ylabel("Positives found (%)")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 102)
    ax.legend(loc="lower right")


@recipe("DET curve (miss vs false alarm, probit axes)", aspect=1.02)
def det_curve(fig):
    ax = fig.subplots()
    nd = NormalDist()
    probit = np.vectorize(lambda p: nd.inv_cdf(min(max(p, 1e-4), 1 - 1e-4)))
    for name, sep, c in [("Base-A", 1.6, pp.NEUTRAL), ("Ours", 2.6, pp.FOCAL)]:
        y, s = _scores(seed=8, n=6000, prev=0.5, sep=sep)
        fpr, tpr, _ = pp.roc_curve(y, s)
        fnr = 1 - tpr
        ax.plot(probit(fpr), probit(fnr), color=c, label=name)
        k = np.argmin(np.abs(fpr - fnr))
        ax.plot(probit(fpr[k]), probit(fnr[k]), "o", color=c, ms=3.5)
        ax.annotate(f"EER {100 * fpr[k]:.1f} %", (probit(fpr[k]), probit(fnr[k])), xytext=(5, 4),
                    textcoords="offset points", fontsize=FS(), color=c)
    ticks = [0.1, 0.5, 2, 5, 10, 20, 40]
    pos = [nd.inv_cdf(t / 100) for t in ticks]
    ax.set_xticks(pos, [f"{t:g}" for t in ticks])
    ax.set_yticks(pos, [f"{t:g}" for t in ticks])
    ax.set_xlim(pos[0], pos[-1])
    ax.set_ylim(pos[0], pos[-1])
    ax.set_aspect("equal")
    ax.set_xlabel("False alarm rate (%)")
    ax.set_ylabel("Miss rate (%)")
    ax.legend(loc="upper right")


@recipe("Decision curve (net benefit)")
def decision_curve(fig):
    ax = fig.subplots()
    y, s = _scores(seed=9, n=3000, prev=0.15, sep=1.5)
    p = 1 / (1 + np.exp(-(s * 1.5 - 2.6)))                    # calibrated-ish risk
    th = np.linspace(0.01, 0.6, 120)
    n = len(y)
    nb = [((p >= t) & (y == 1)).sum() / n - ((p >= t) & (y == 0)).sum() / n * t / (1 - t) for t in th]
    prev = y.mean()
    nb_all = prev - (1 - prev) * th / (1 - th)
    ax.plot(th, nb, color=pp.FOCAL, label="model")
    ax.plot(th, nb_all, color=pp.NEUTRAL, lw=1, label="treat all")
    ax.axhline(0, color=pp.TEXT, lw=0.8, label="treat none")
    ax.set_ylim(-0.03, prev + 0.02)
    ax.set_xlim(0, 0.6)
    ax.set_xlabel("Threshold probability")
    ax.set_ylabel("Net benefit")
    ax.legend(loc="upper right")


def _clusters(seed=10):
    rng = np.random.default_rng(seed)
    C = np.array([[0, 0], [3, 0.5], [1.5, 2.6]])
    X = np.vstack([rng.normal(c, s, (90, 2)) for c, s in zip(C, [0.6, 0.8, 0.5])])
    return X, np.repeat([0, 1, 2], 90)


def _kmeans(X, k, seed=0, it=30):
    rng = np.random.default_rng(seed)
    cen = X[rng.choice(len(X), k, replace=False)]
    for _ in range(it):
        lab = np.argmin(((X[:, None] - cen[None]) ** 2).sum(-1), 1)
        cen = np.array([X[lab == j].mean(0) if np.any(lab == j) else cen[j] for j in range(k)])
    return lab, ((X - cen[lab]) ** 2).sum()


@recipe("Silhouette plot (cluster quality)", aspect=0.85)
def silhouette(fig):
    ax = fig.subplots()
    X, lab = _clusters()
    D = np.sqrt(((X[:, None] - X[None]) ** 2).sum(-1))
    sil = np.empty(len(X))
    for i in range(len(X)):
        own = lab == lab[i]
        a = D[i, own].sum() / (own.sum() - 1)
        b = min(D[i, lab == j].mean() for j in set(lab) - {lab[i]})
        sil[i] = (b - a) / max(a, b)
    y0, colors = 0, [pp.FOCAL, "#E69F00", "#009E73"]
    for j, c in enumerate(colors):
        v = np.sort(sil[lab == j])
        ax.fill_betweenx(np.arange(y0, y0 + v.size), 0, v, color=c, lw=0)
        ax.text(-0.04, y0 + v.size / 2, f"C{j + 1}", ha="right", va="center", fontsize=FS())
        y0 += v.size + 8
    ax.vlines(sil.mean(), -4, y0 - 8, color=pp.TEXT, lw=0.8, ls="--")
    ax.text(sil.mean(), y0 + 2, f"mean {sil.mean():.2f}", fontsize=FS(), va="bottom", ha="center")
    ax.set_ylim(-4, y0 + 18)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xlim(-0.2, 1)
    ax.set_xlabel("Silhouette coefficient")


@recipe("Elbow plot (choosing k)")
def elbow(fig):
    ax = fig.subplots()
    X, _ = _clusters()
    ks = np.arange(1, 9)
    inertia = [min(_kmeans(X, k, seed=s)[1] for s in range(4)) for k in ks]
    ax.plot(ks, inertia, color=pp.TEXT, marker="o", ms=3.5, lw=1)
    ax.plot(3, inertia[2], "o", ms=8, mfc="none", mec=pp.FOCAL, mew=1.4)
    ax.annotate("elbow: k = 3", (3, inertia[2]), xytext=(14, 16), textcoords="offset points",
                color=pp.FOCAL, fontsize=FS(), arrowprops=dict(arrowstyle="-", color=pp.FOCAL, lw=0.6))
    ax.set_xticks(ks)
    ax.set_xlabel("Number of clusters k")
    ax.set_ylabel("Within-cluster sum of squares")
    ax.set_ylim(0, max(inertia) * 1.05)


@recipe("MCMC trace + autocorrelation", width="full", aspect=0.3)
def trace_acf(fig):
    a, b = fig.subplots(1, 2, gridspec_kw=dict(width_ratios=[2.2, 1]))
    rng = np.random.default_rng(11)
    colors = [pp.FOCAL, "#E69F00", "#009E73"]
    for c, col in enumerate(colors):
        x = np.empty(2000)
        x[0] = rng.normal(0, 2)
        for t in range(1, 2000):                          # AR(1) chain, rho = 0.9
            x[t] = 0.9 * x[t - 1] + rng.normal(0, 0.44)
        a.plot(x, color=col, lw=0.4, alpha=0.8, label=f"chain {c + 1}")
        lags = np.arange(41)
        xc = x - x.mean()
        acf = [1.0] + [np.dot(xc[:-k], xc[k:]) / np.dot(xc, xc) for k in lags[1:]]
        b.plot(lags, acf, color=col, lw=1)
    a.set_xlabel("Iteration")
    a.set_ylabel(r"$\theta$")
    for line in a.legend(ncols=3, loc="lower left", bbox_to_anchor=(0, 1)).get_lines():
        line.set_linewidth(1.5)                               # thin traces, readable swatches
        line.set_alpha(1)
    a.set_xlim(0, 2000)
    b.axhline(0, color=pp.TEXT, lw=0.6)
    b.axhspan(-1.96 / np.sqrt(2000), 1.96 / np.sqrt(2000), color=pp.GRID, lw=0)
    b.set_xlabel("Lag")
    b.set_ylabel("Autocorrelation")
    b.set_ylim(-0.2, 1.02)


@recipe("Funnel plot (publication bias check)", aspect=0.9)
def funnel_plot(fig):
    ax = fig.subplots()
    rng = np.random.default_rng(12)
    se = rng.uniform(0.04, 0.45, 40)
    eff = rng.normal(-0.25, se)
    keep = (eff < -0.1) | (se < 0.2)                          # small null studies missing
    se, eff = se[keep], eff[keep]
    w = 1 / se ** 2
    pooled = np.sum(w * eff) / w.sum()
    s = np.linspace(0, 0.5, 50)
    ax.fill_betweenx(s, pooled - 1.96 * s, pooled + 1.96 * s, color=pp.GRID, lw=0)
    ax.plot(pooled - 1.96 * s, s, color=pp.NEUTRAL, lw=0.6, ls="--")
    ax.plot(pooled + 1.96 * s, s, color=pp.NEUTRAL, lw=0.6, ls="--")
    ax.axvline(pooled, color=pp.FOCAL, lw=1)
    ax.scatter(eff, se, s=12, color=pp.TEXT, lw=0, zorder=3)
    ax.set_ylim(0.5, 0)                                       # precise studies on top
    ax.set_xlabel("Effect size (log odds ratio)")
    ax.set_ylabel("Standard error")
    ax.set_title("bottom-right gap: small null studies missing", fontsize=FS(), loc="left")

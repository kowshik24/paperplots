"""17. Time and order: schedules, calendars, ranks over time, many runs."""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

import paperplots as pp
from _registry import recipe


@recipe("Gantt chart (tasks over time)", width="full", aspect=0.34)
def gantt(fig):
    ax = fig.subplots()
    tasks = [("Data collection", 0, 6, "Data"), ("Cleaning + dedup", 4, 9, "Data"),
             ("Pre-training", 8, 20, "Training"), ("SFT", 19, 23, "Training"),
             ("RLHF", 22, 28, "Training"), ("Evaluation", 24, 30, "Evaluation"),
             ("Paper writing", 26, 32, "Evaluation")]
    colors = {"Data": "#B9B9B9", "Training": pp.FOCAL, "Evaluation": "#E69F00"}
    y = np.arange(len(tasks))[::-1]
    for yi, (_, s, e, kind) in zip(y, tasks):
        ax.barh(yi, e - s, left=s, height=0.6, color=colors[kind], lw=0)
    ax.set_yticks(y, [t[0] for t in tasks])
    ax.set_xlim(0, 32)
    ax.set_xticks(range(0, 33, 4))
    ax.set_xlabel("Week")
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.axvline(25, color=pp.TEXT, lw=0.7, ls=":")
    ax.text(25.3, y[0], "deadline", va="center", fontsize=plt.rcParams["legend.fontsize"])
    ax.legend(handles=[Patch(color=c, label=k) for k, c in colors.items()], ncols=3,
              loc="lower left", bbox_to_anchor=(0, 1))


@recipe("Calendar heatmap (one square per day)", width="full", aspect=0.2)
def calendar_heatmap(fig):
    ax = fig.subplots()
    rng = np.random.default_rng(1)
    days = np.arange(364)                          # 2024-01-01 was a Monday
    week, dow = days // 7, days % 7
    vals = 40 + 30 * np.sin(2 * np.pi * days / 364 - 1.2) - 25 * (dow >= 5)
    vals = np.clip(vals + rng.normal(0, 10, days.size), 0, None)
    M = np.full((7, 52), np.nan)
    M[dow, week] = vals
    m = ax.pcolormesh(np.arange(53), np.arange(8), M, cmap="Blues", edgecolors="white",
                      linewidth=0.6)
    ax.set_ylim(7, 0)
    ax.set_aspect("equal")
    ax.set_yticks([0.5, 2.5, 4.5], ["Mon", "Wed", "Fri"])
    starts = [0, 31, 60, 91, 121, 152, 182, 213, 244, 274, 305, 335]
    ax.set_xticks([s / 7 for s in starts], ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
                                            "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"], ha="left")
    ax.xaxis.tick_top()
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(m, ax=ax, fraction=0.02, pad=0.01)
    cb.set_label("GPU hours / day")
    cb.outline.set_visible(False)


@recipe("Streamgraph (mix over time, centred)", width="full", aspect=0.36)
def streamgraph(fig):
    ax = fig.subplots()
    t = np.linspace(0, 100, 200)
    names = ["Web", "Code", "Math", "Books", "Dialogue"]
    bumps = [(30, 25, 1.0), (55, 18, 0.8), (70, 12, 0.6), (20, 30, 0.5), (85, 10, 0.7)]
    ys = [0.3 + a * np.exp(-0.5 * ((t - c) / w) ** 2) for c, w, a in bumps]
    colors = [pp.lighten(pp.FOCAL, x) for x in (0.0, 0.3, 0.5, 0.7)] + ["#E69F00"]
    polys = ax.stackplot(t, ys, baseline="wiggle", colors=colors, lw=0)
    # name each stream at its right end, at the stream's vertical centre
    for p, n, c in zip(polys, names, colors):
        v = p.get_paths()[0].vertices
        right = v[np.isclose(v[:, 0], t[-1])]
        ax.text(t[-1] + 1.5, right[:, 1].mean(), n, va="center", color=pp.TEXT,
                fontsize=plt.rcParams["legend.fontsize"])
    ax.set_xlim(0, 100)
    ax.set_xlabel("Training progress (%)")
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_title("thickness = tokens per batch (relative)", fontsize=plt.rcParams["legend.fontsize"],
                 loc="left")


@recipe("Horizon chart (many series, folded bands)", width="full", aspect=0.42)
def horizon(fig):
    rng = np.random.default_rng(2)
    n, band = 6, 10.0
    axes = fig.subplots(n, 1, sharex=True, gridspec_kw=dict(hspace=0.08))
    t = np.arange(300)
    pos = [pp.lighten(pp.FOCAL, a) for a in (0.65, 0.35, 0.0)]
    neg = [pp.lighten("#D55E00", a) for a in (0.65, 0.35, 0.0)]
    for k, ax in enumerate(axes):
        v = np.convolve(rng.normal(0, 4, t.size + 20), np.ones(21) / 21 * 4.5, "valid")[:t.size]
        v += 12 * np.sin(2 * np.pi * (t + 40 * k) / 300)
        for j in range(3):                         # fold each band onto the same strip
            ax.fill_between(t, 0, np.clip(v - j * band, 0, band), color=pos[j], lw=0)
            ax.fill_between(t, 0, np.clip(-v - j * band, 0, band), color=neg[j], lw=0)
        ax.set_ylim(0, band)
        ax.set_yticks([])
        ax.set_ylabel(f"GPU {k}", rotation=0, ha="right", va="center")
        for s in ("left", "top", "right"):
            ax.spines[s].set_visible(False)
        if k < n - 1:
            ax.tick_params(axis="x", length=0)
            ax.spines["bottom"].set_visible(False)
    axes[-1].set_xlabel("Time (min)")
    axes[-1].set_xlim(0, 299)
    axes[0].set_title("utilisation vs. fleet mean: blue above, orange below; each shade = 10 points",
                      fontsize=plt.rcParams["legend.fontsize"], loc="left")


@recipe("Bump chart (rank over time)", aspect=0.8)
def bump(fig):
    ax = fig.subplots()
    steps = ["v1", "v2", "v3", "v4", "v5"]
    ranks = {"Ours": [4, 3, 2, 1, 1], "Base-A": [1, 1, 1, 2, 3], "Base-B": [2, 2, 4, 3, 2],
             "Base-C": [3, 4, 3, 4, 5], "Base-D": [5, 5, 5, 5, 4]}
    x = np.arange(len(steps))
    fs = plt.rcParams["legend.fontsize"]
    for n, r in ranks.items():
        c, lw, z = (pp.FOCAL, 2.0, 3) if n == "Ours" else (pp.NEUTRAL, 1.0, 2)
        ax.plot(x, r, color=c, lw=lw, marker="o", ms=4, zorder=z)
        ax.text(-0.15, r[0], n, ha="right", va="center", color=c, fontsize=fs)
        ax.text(x[-1] + 0.15, r[-1], n, ha="left", va="center", color=c, fontsize=fs)
    ax.set_ylim(5.5, 0.5)
    ax.set_yticks([])
    ax.set_xticks(x, steps)
    ax.set_xlim(-0.9, x[-1] + 0.9)
    ax.set_xlabel("Benchmark release")
    ax.spines["left"].set_visible(False)
    ax.set_title("rank (1 = best)", fontsize=fs, loc="left")


@recipe("Spaghetti plot (every run + median)")
def spaghetti(fig):
    ax = fig.subplots()
    rng = np.random.default_rng(3)
    steps = np.linspace(0, 1, 120)
    runs = 200 * (1 - np.exp(-steps[None] * rng.uniform(2.5, 5, (24, 1)))) \
        + rng.normal(0, 6, (24, steps.size)).cumsum(1) * 0.3
    runs[7, 70:] = runs[7, 70] - 300 * (steps[70:] - steps[70]) ** 1.3 \
        + rng.normal(0, 3, 50).cumsum()                          # one run collapses
    ax.plot(steps, runs.T, color=pp.NEUTRAL, lw=0.5, alpha=0.6)
    ax.plot(steps, runs[7], color=pp.TEXT, lw=0.8)               # the outlier, called out
    ax.plot(steps, np.median(runs, 0), color=pp.FOCAL, lw=2, label="median of 24 seeds")
    ax.annotate("one seed collapses", (steps[105], runs[7, 105]), xytext=(-40, -22),
                textcoords="offset points", ha="right", va="center", color=pp.TEXT,
                fontsize=plt.rcParams["legend.fontsize"],
                arrowprops=dict(arrowstyle="-", color=pp.TEXT, lw=0.6))
    ax.set_xlabel("Environment steps (M)")
    ax.set_ylabel("Episode return")
    ax.legend(loc="upper left")


@recipe("Swimmer plot (one bar per subject)", aspect=0.9)
def swimmer(fig):
    ax = fig.subplots()
    rng = np.random.default_rng(4)
    n = 14
    dur = np.sort(rng.uniform(3, 30, n))
    arm = rng.random(n) < 0.5
    y = np.arange(n)
    ax.barh(y, dur, color=np.where(arm, pp.FOCAL, "#B9B9B9"), height=0.6, lw=0)
    resp = rng.uniform(1.5, 0.6 * dur)
    ax.scatter(resp, y, marker="^", s=14, color="white", edgecolor=pp.TEXT, lw=0.7, zorder=3,
               label="response")
    prog = rng.random(n) < 0.55
    ax.scatter(dur[prog], y[prog], marker="o", s=12, color=pp.TEXT, zorder=3, label="progression")
    ongoing = ~prog
    ax.scatter(dur[ongoing] + 0.9, y[ongoing], marker=">", s=12, color=pp.TEXT, zorder=3,
               label="still on treatment")
    ax.set_yticks(y, [f"P{i + 1:02d}" for i in y])
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, 34)
    ax.set_xlabel("Months on treatment")
    handles, labels = ax.get_legend_handles_labels()
    handles += [Patch(color=pp.FOCAL), Patch(color="#B9B9B9")]
    labels += ["arm A", "arm B"]
    ax.legend(handles, labels, loc="lower right", ncols=1)


@recipe("Event study (effect before and after)")
def event_study(fig):
    ax = fig.subplots()
    rel = np.arange(-6, 7)
    rng = np.random.default_rng(5)
    est = np.where(rel < 0, rng.normal(0, 0.15, rel.size), 0.4 + 1.6 * (1 - np.exp(-rel / 2.5)))
    est[rel == -1] = 0                                     # reference period
    se = np.where(rel == -1, 0, 0.25 + 0.03 * np.abs(rel))
    ax.axhline(0, color=pp.TEXT, lw=0.7)
    ax.axvline(-0.5, color=pp.NEUTRAL, lw=0.7, ls="--")
    pre, post = rel < 0, rel >= 0
    for m, c in ((pre, pp.NEUTRAL), (post, pp.FOCAL)):
        ax.errorbar(rel[m], est[m], yerr=1.96 * se[m], fmt="o", ms=3.5, color=c,
                    elinewidth=0.9, capsize=0)
    ax.set_xticks(rel[::2])
    ax.set_xlabel("Months relative to deployment")
    ax.set_ylabel("Effect on resolution rate (pp)")
    ax.set_title("95 % CI; month −1 = reference; pre-trends ≈ 0",
                 fontsize=plt.rcParams["legend.fontsize"], loc="left")


@recipe("Hovmöller diagram (time vs place)", aspect=0.9)
def hovmoller(fig):
    ax = fig.subplots()
    lon = np.linspace(0, 360, 145)
    t = np.linspace(0, 90, 120)
    L, T = np.meshgrid(lon, t)
    anom = 1.5 * np.sin(np.radians(2 * L - 8 * T)) * np.exp(-((L - 160) / 90) ** 2) \
        + 0.6 * np.sin(np.radians(L + 3 * T))
    lim = np.abs(anom).max()
    m = ax.pcolormesh(lon, t, anom, cmap="RdBu_r", vmin=-lim, vmax=lim, rasterized=True)
    ax.set_xticks([0, 90, 180, 270, 360], ["0°", "90°E", "180°", "90°W", "0°"])
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Day")
    ax.set_ylim(90, 0)                                   # time runs down, by convention
    cb = fig.colorbar(m, ax=ax, fraction=0.05, pad=0.02)
    cb.set_label("Rainfall anomaly (mm/day)")
    cb.outline.set_visible(False)

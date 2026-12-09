"""Phase 4 chart helpers: each test pins the behaviour a reader relies on."""
import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib import colors as mcolors

import paperplots as pp


@pytest.fixture(autouse=True)
def _style():
    pp.set_style("neurips")
    yield
    plt.close("all")


def _lum(c):
    r, g, b = mcolors.to_rgb(c)
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def _ytick_text(ax):
    return [t.get_text() for t in ax.get_yticklabels()]   # bottom -> top


def test_bootstrap_ci_contains_mean_and_is_deterministic():
    x = np.random.default_rng(1).normal(70, 10, 3000)
    lo, hi = pp.bootstrap_ci(x, n=2000)
    assert lo < x.mean() < hi
    assert (lo, hi) == pp.bootstrap_ci(x, n=2000)
    lo2, hi2 = pp.bootstrap_ci(x[:300], n=2000)
    assert hi2 - lo2 > hi - lo                     # fewer items, wider CI


def test_sequential_gets_darker():
    cs = pp.sequential(5)
    assert len(cs) == 5
    assert all(_lum(a) > _lum(b) for a, b in zip(cs, cs[1:]))


def test_win_tie_loss_segments_and_labels():
    fig, ax = plt.subplots()
    pp.win_tie_loss(ax, ["A", "B"], win=[60, 30], tie=[30, 5], loss=[10, 65])
    assert _ytick_text(ax) == ["B", "A"]           # first opponent on top
    widths = sorted(round(p.get_width()) for p in ax.patches)
    assert widths == [5, 10, 30, 30, 60, 65]
    shown = {t.get_text() for t in ax.texts}
    assert "60%" in shown and "10%" in shown and "5%" not in shown  # < 8 % unlabeled


def test_dot_ci_best_on_top_and_focal_coloured():
    fig, ax = plt.subplots()
    pp.dot_ci(ax, ["a", "b", "Ours"], [1.0, 3.0, 2.0], [0.5, 2.5, 1.5],
              [1.5, 3.5, 2.5], focal="Ours")
    assert _ytick_text(ax) == ["a", "Ours", "b"]
    lab = {t.get_text(): t for t in ax.get_yticklabels()}
    assert mcolors.same_color(lab["Ours"].get_color(), pp.FOCAL)
    fig, ax = plt.subplots()
    pp.dot_ci(ax, ["a", "b"], [1.0, 3.0], [0, 2], [2, 4], higher_better=False)
    assert _ytick_text(ax) == ["b", "a"]           # lower is better: a on top


def test_delta_bars_sorted_and_signed_colours():
    fig, ax = plt.subplots()
    pp.delta_bars(ax, ["x", "y", "z"], [2.0, -1.0, 5.0])
    assert _ytick_text(ax) == ["y", "x", "z"]      # largest gain on top
    fills = [p.get_facecolor() for p in ax.patches]
    assert not mcolors.same_color(fills[0], pp.FOCAL)   # the loss
    assert mcolors.same_color(fills[2], pp.FOCAL)


def test_dumbbell_sorted_by_change():
    fig, ax = plt.subplots()
    pp.dumbbell(ax, ["p", "q", "r"], before=[10, 20, 30], after=[15, 40, 31])
    assert _ytick_text(ax) == ["r", "p", "q"]


def test_reliability_ece():
    fig, ax = plt.subplots()
    ece = pp.reliability_diagram(ax, np.full(100, 0.9), np.ones(100))
    assert ece == pytest.approx(0.1)               # 90 % confident, 100 % right
    rng = np.random.default_rng(0)
    conf = rng.uniform(0, 1, 200_000)
    fig, ax = plt.subplots()
    ece = pp.reliability_diagram(ax, conf, rng.uniform(0, 1, conf.size) < conf)
    assert ece < 0.01                              # calibrated by construction
    assert any("ECE" in t.get_text() for t in ax.texts)


def test_raincloud_half_violin_and_all_points():
    fig, ax = plt.subplots()
    data = [np.random.default_rng(i).normal(i, 1, 50) for i in range(3)]
    pp.raincloud(ax, data, ["a", "b", "c"])
    bodies = [c for c in ax.collections if isinstance(c, plt.matplotlib.collections.PolyCollection)]
    for i, body in enumerate(bodies):
        assert body.get_paths()[0].vertices[:, 0].max() <= i + 1e-9   # left half only
    pts = [c for c in ax.collections if isinstance(c, plt.matplotlib.collections.PathCollection)]
    assert sum(len(c.get_offsets()) for c in pts) == 150


def test_sig_bracket_label_above_between():
    fig, ax = plt.subplots()
    ax.set_ylim(0, 10)
    pp.sig_bracket(ax, 0, 1, 8, "p < 0.01")
    t = ax.texts[-1]
    assert t.get_text() == "p < 0.01"
    assert t.xy[0] == pytest.approx(0.5) and t.xy[1] > 8

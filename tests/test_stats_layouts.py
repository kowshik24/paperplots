"""Known-answer tests for the estimators and layout helpers."""
import itertools
import math

import matplotlib.pyplot as plt
import numpy as np
import pytest

import paperplots as pp


# ---------------------------------------------------------------- estimators
def test_roc_and_pr_known_values():
    y = [0, 0, 1, 1]
    s = [0.1, 0.4, 0.35, 0.8]
    fpr, tpr, auc = pp.roc_curve(y, s)
    assert auc == pytest.approx(0.75)
    assert (fpr[0], tpr[0], fpr[-1], tpr[-1]) == (0, 0, 1, 1)
    rec, prec, ap = pp.pr_curve(y, s)
    assert ap == pytest.approx(0.5 * 1 + 0.5 * 2 / 3)
    assert rec[-1] == 1


def test_roc_ties_count_half():
    _, _, auc = pp.roc_curve([0, 1], [0.5, 0.5])
    assert auc == pytest.approx(0.5)


def test_pass_at_k_matches_brute_force():
    n, c = 7, 3
    for k in range(1, n + 1):
        draws = list(itertools.combinations(range(n), k))
        hit = np.mean([any(i < c for i in d) for d in draws])
        assert pp.pass_at_k(n, c, k) == pytest.approx(hit)
    assert pp.pass_at_k(10, 0, 5) == 0
    assert np.allclose(pp.pass_at_k(10, 3, np.array([1, 10])), [0.3, 1])


def test_kaplan_meier_textbook():
    t, s, lo, hi = pp.kaplan_meier([1, 2, 3, 4, 5], [1, 1, 0, 1, 1])
    assert list(t) == [0, 1, 2, 4, 5]
    assert np.allclose(s, [1, 0.8, 0.6, 0.3, 0])
    assert np.all(lo <= s + 1e-12) and np.all(hi >= s - 1e-12)
    assert np.all((lo >= 0) & (hi <= 1))


def test_critical_difference_demsar():
    scores = np.tile([4.0, 3.0, 2.0, 1.0], (10, 1))     # 10 datasets, 4 methods
    ranks, cd = pp.critical_difference(scores)
    assert np.allclose(ranks, [1, 2, 3, 4])
    assert cd == pytest.approx(2.569 * math.sqrt(4 * 5 / 60), rel=1e-3)
    ranks, _ = pp.critical_difference([[1, 1, 0]])      # ties share the mean rank
    assert np.allclose(ranks, [1.5, 1.5, 3])


def test_performance_profile():
    costs = [[1, 2], [2, 2], [4, 1]]                   # problems x solvers
    rho = pp.performance_profile(costs, [1, 2, 4])
    assert np.allclose(rho, [[2 / 3, 2 / 3, 1], [2 / 3, 1, 1]])
    rho = pp.performance_profile([[1, np.inf]], [1, 100])   # failure never counts
    assert np.allclose(rho, [[1, 1], [0, 0]])


def test_power_law_fit_exact():
    x = np.array([1, 10, 100, 1000])
    a, b = pp.power_law_fit(x, 3 * x ** -0.5)
    assert (a, b) == (pytest.approx(3), pytest.approx(-0.5))


def test_kde_integrates_to_one_and_qq_is_straight_for_normal():
    x = np.random.default_rng(0).normal(2, 1, 500)
    grid = np.linspace(-4, 8, 2000)
    d = pp.kde(x, grid)
    assert d.sum() * (grid[1] - grid[0]) == pytest.approx(1, abs=0.01)
    th, smp = pp.qq_points(x)
    assert len(th) == 500 and np.all(np.diff(smp) >= 0)
    assert np.corrcoef(th, smp)[0, 1] > 0.99
    assert th[0] == pytest.approx(-th[-1])


# ------------------------------------------------------------------ layouts
def test_ratio_axes_share_x_and_hide_top_ticks():
    pp.set_style("icml")
    fig = plt.figure(figsize=pp.figsize("icml", "half", 0.9))
    ax, axr = pp.ratio_axes(fig, ratio=3)
    fig.draw_without_rendering()
    assert ax.get_shared_x_axes().joined(ax, axr)
    h = ax.get_position().height / axr.get_position().height
    assert h == pytest.approx(3, rel=0.05)
    assert not any(t.get_visible() and t.get_text() for t in ax.get_xticklabels())
    plt.close(fig)


def test_broken_axis_limits():
    fig = plt.figure(figsize=(3, 2.5))
    top, bottom = pp.broken_axis(fig, (90, 100), (0, 10))
    assert top.get_ylim() == (90, 100) and bottom.get_ylim() == (0, 10)
    assert not top.spines["bottom"].get_visible()
    plt.close(fig)


def test_marginal_axes_shared():
    fig = plt.figure(figsize=(3, 3))
    ax, top, right = pp.marginal_axes(fig)
    assert ax.get_shared_x_axes().joined(ax, top)
    assert ax.get_shared_y_axes().joined(ax, right)
    plt.close(fig)


def test_zoom_inset_has_limits():
    fig, ax = plt.subplots(figsize=(3, 2))
    ax.plot([0, 10], [0, 10])
    ins = pp.zoom_inset(ax, [0.6, 0.1, 0.35, 0.35], (1, 2), (1, 2))
    assert ins.get_xlim() == (1, 2) and ins.get_ylim() == (1, 2)
    plt.close(fig)


def test_beeswarm_points_do_not_overlap():
    pp.set_style("icml")
    fig, ax = plt.subplots(figsize=(3, 2.4))
    rng = np.random.default_rng(1)
    data = [rng.normal(0, 1, 60), rng.normal(1, 0.5, 60)]
    cols = pp.beeswarm(ax, data, ["A", "B"], size=3)
    fig.draw_without_rendering()
    d = 3 * fig.dpi / 72
    for col in cols:
        pts = col.get_offset_transform().transform(col.get_offsets())
        gaps = np.linalg.norm(pts[:, None] - pts[None], axis=-1)
        gaps[np.diag_indices(len(pts))] = np.inf
        assert gaps.min() >= 0.9 * d
    plt.close(fig)


def test_squarify_areas_and_cover():
    sizes = [6, 6, 4, 3, 2, 2, 1]
    rects = pp.squarify(sizes, 0, 0, 6, 4)
    areas = [w * h for _, _, w, h in rects]
    assert np.allclose(areas, np.array(sizes) / sum(sizes) * 24)
    for x, y, w, h in rects:
        assert x >= -1e-9 and y >= -1e-9 and x + w <= 6 + 1e-9 and y + h <= 4 + 1e-9


# ------------------------------------------------------------------- tables
def test_cell_colours_and_ablation_table():
    tex = pp.booktabs_table(["A", "B"], ["x", "y"], [[1, 2], [3, 4]],
                            cell_cmap="Blues")
    assert tex.count(r"\cellcolor[HTML]") == 4
    tex = pp.ablation_table(["Aug.", "EMA"], [[1, 1], [0, 1], [1, 0]],
                            ["Acc."], [[80.1], [77.0], [78.2]])
    assert tex.count(r"\checkmark") == 4 and tex.count(r"\textbf{80.1}") == 1


def test_sparkline_writes_pdf(tmp_path):
    snippet = pp.sparkline([1, 3, 2, 5], tmp_path / "s1")
    assert (tmp_path / "s1.pdf").exists() and r"\includegraphics" in snippet


# ------------------------------------------------------------------- output
def test_save_is_byte_reproducible(tmp_path):
    pp.set_style("icml")
    outs = []
    for i in range(2):
        fig, ax = plt.subplots(figsize=(3, 2))
        ax.plot([0, 1], [0, 1])
        pp.save(fig, str(tmp_path / f"f{i}"), formats=("pdf",), checks=False)
        plt.close(fig)
        outs.append((tmp_path / f"f{i}.pdf").read_bytes())
    assert outs[0] == outs[1]


def test_palette_option():
    pp.set_style("ieee", palette="bw")
    cyc = plt.rcParams["axes.prop_cycle"].by_key()
    assert len(set(cyc["linestyle"])) == 4
    pp.set_style("icml", palette="muted")
    assert plt.rcParams["axes.prop_cycle"].by_key()["color"][0] == "#CC6677"
    pp.set_style("icml")

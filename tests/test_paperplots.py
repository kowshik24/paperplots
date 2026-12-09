"""Regression tests for the plotting helpers (one test per fixed bug)."""
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pytest

import paperplots as pp


@pytest.fixture(autouse=True)
def _close():
    yield
    plt.close("all")


def _value_labels(ax):
    return {t.get_text(): t.get_fontweight() for t in ax.texts}


def test_focal_value_not_bold_when_a_baseline_wins():
    pp.set_style("neurips")
    fig, ax = plt.subplots()
    pp.grouped_bars(ax, ["A", "B"], {"Ours": [76.1, 90.0], "Base": [77.6, 80.0]},
                    focal="Ours")
    w = _value_labels(ax)
    assert w["76.1"] == "normal"      # Ours loses on A: must not look best
    assert w["77.6"] == "bold"        # the real winner is bold
    assert w["90.0"] == "bold"


def test_bold_ties():
    pp.set_style("neurips")
    fig, ax = plt.subplots()
    pp.grouped_bars(ax, ["A"], {"Ours": [70.0], "Base": [70.0]}, focal="Ours")
    assert set(_value_labels(ax).values()) == {"bold"}


def test_label_line_ends_stay_on_their_lines():
    pp.set_style("neurips")
    fig, ax = plt.subplots(figsize=pp.figsize("neurips", "half"))
    x = np.linspace(0, 10, 50)
    # lines added before limits are final (autoscale is lazy) and ends close
    lines = [ax.plot(x, x * k)[0] for k in (1.0, 1.02, 1.04, 3.0)]
    for ln, n in zip(lines, "abcd"):
        ln.set_label(n)
    pp.label_line_ends(ax, lines)
    fig.draw_without_rendering()
    r = fig.canvas.get_renderer()
    labels = {t.get_text(): t for t in ax.texts}
    boxes = [t.get_window_extent(r) for t in labels.values()]
    for i in range(len(boxes)):            # no two labels overlap
        for j in range(i + 1, len(boxes)):
            assert not boxes[i].overlaps(boxes[j])
    # the isolated line's label sits at its end, within half a label height
    end = ax.transData.transform((x[-1], x[-1] * 3.0))
    box = labels["d"].get_window_extent(r)
    assert abs((box.y0 + box.y1) / 2 - end[1]) < box.height / 2


def test_heatmap_constant_values():
    pp.set_style("neurips")
    fig, ax = plt.subplots()
    pp.annotated_heatmap(ax, np.zeros((2, 2)), ["r1", "r2"], ["c1", "c2"])
    fig.draw_without_rendering()


def test_heatmap_sequential_when_center_none():
    pp.set_style("neurips")
    fig, ax = plt.subplots()
    M = np.array([[-5.0, -1.0], [-0.5, -3.0]])
    im, cb = pp.annotated_heatmap(ax, M, ["r1", "r2"], ["c1", "c2"], cmap="Reds_r",
                                  center=None)
    assert im.norm.vmin == -5.0 and im.norm.vmax == -0.5


def test_booktabs_ties_and_nan():
    mean = np.array([[1.0, np.nan], [2.0, 3.0], [2.0, 1.0]])
    tex = pp.booktabs_table(["a", "b", "c"], ["x", "y"], mean)
    lines = {l.split(" & ")[0]: l for l in tex.splitlines() if " & " in l}
    assert r"\textbf{2.0}" in lines["b"] and r"\textbf{2.0}" in lines["c"]
    assert r"\underline{1.0}" in lines["a"]          # next distinct value
    assert "nan" not in tex
    assert "--" in lines["a"]                         # missing shown as a dash
    assert r"\textbf{3.0}" in lines["b"] and r"\underline{1.0}" in lines["c"]


def test_mplstyle_matches_set_style():
    from pathlib import Path
    pp.set_style("neurips")
    want = dict(mpl.rcParams)
    path = Path(pp.__file__).with_name("neurips.mplstyle")
    got = mpl.rc_params_from_file(str(path), use_default_template=False)
    assert len(got) > 40
    for k, v in got.items():
        assert want[k] == v, k


def test_heatmap_negative_values_use_true_minus():
    pp.set_style("neurips")
    fig, ax = plt.subplots()
    pp.annotated_heatmap(ax, np.array([[-3.1, 2.0]]), ["r"], ["a", "b"])
    cells = sorted(t.get_text() for t in ax.texts)
    assert cells == ["+2.0", "−3.1"]          # U+2212, as on the axes


def test_journal_text_not_at_the_5pt_floor():
    pp.set_style("nature")
    assert (mpl.rcParams["axes.labelsize"], mpl.rcParams["legend.fontsize"],
            mpl.rcParams["xtick.labelsize"]) == (7, 6, 6)

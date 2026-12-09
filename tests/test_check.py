"""pp.check must flag each planted defect, and stay quiet on clean figures."""
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pytest

import paperplots as pp


@pytest.fixture(autouse=True)
def _style():
    pp.set_style("neurips")
    yield
    plt.close("all")


def _clean():
    fig, ax = plt.subplots(figsize=pp.figsize("neurips", "half"))
    ax.plot([0, 1, 2], [0, 1, 4], label="a")
    ax.set_xlabel("Steps")
    ax.set_ylabel("Loss")
    return fig, ax


def _has(issues, word):
    return any(word in i for i in issues)


def test_clean_figure_passes():
    fig, _ = _clean()
    assert pp.check(fig) == []


def test_overlapping_text():
    fig, ax = _clean()
    ax.text(0.5, 0.5, "first label", transform=ax.transAxes)
    ax.text(0.52, 0.5, "second label", transform=ax.transAxes)
    assert _has(pp.check(fig), "overlap")


def test_crowded_tick_labels():
    fig, ax = _clean()
    ax.set_xticks(np.linspace(0, 2, 15), [f"label{i}" for i in range(15)])
    assert _has(pp.check(fig), "overlap")


def test_text_too_small():
    fig, ax = _clean()
    ax.text(0.1, 0.9, "tiny", fontsize=4, transform=ax.transAxes)
    assert _has(pp.check(fig), "4.0 pt")


def test_ignores_ticks_outside_view():
    fig, ax = _clean()
    ax.set_xticks([-10, 0, 1, 2, 10])
    ax.set_xlim(0, 2)
    assert pp.check(fig) == []


def test_figure_grows_past_designed_width():
    # no layout engine, so nothing pulls the note back inside
    fig, ax = plt.subplots(figsize=pp.figsize("neurips", "half"), layout="none")
    ax.annotate("a long note placed past the right edge", (1.02, 0.5),
                xycoords="axes fraction", annotation_clip=False)
    assert _has(pp.check(fig), "wide")


def test_text_on_a_line():
    fig, ax = _clean()
    ax.annotate("on the line", (1, 1), ha="center", va="center")
    assert _has(pp.check(fig), "sits on data")


def test_text_on_scatter_points():
    fig, ax = _clean()
    ax.scatter([1.5], [1.0], s=20)
    ax.annotate("on a point", (1.5, 1.0), ha="center", va="center")
    assert _has(pp.check(fig), "sits on data")


def test_legend_on_bars():
    fig, ax = plt.subplots(figsize=pp.figsize("neurips", "half"))
    ax.bar([0, 1, 2], [9, 10, 9], label="bars")
    ax.legend(loc="center")
    assert _has(pp.check(fig), "legend")


def test_type3_fonts_in_pdf(tmp_path):
    fig, _ = _clean()
    mpl.rcParams["pdf.fonttype"] = 3
    issues = pp.save(fig, str(tmp_path / "f"), formats=("pdf",))
    assert _has(issues, "Type 3")


def test_save_clean_returns_empty(tmp_path):
    fig, _ = _clean()
    assert pp.save(fig, str(tmp_path / "f")) == []
    assert (tmp_path / "f.pdf").exists() and (tmp_path / "f.png").exists()


def test_missing_font_falls_back():
    mpl.rcParams["font.serif"] = ["No Such Font", "DejaVu Serif"]
    fig, _ = _clean()
    assert _has(pp.check(fig), "No Such Font")


def test_second_choice_font_is_not_a_fallback():
    mpl.rcParams["font.serif"] = ["No Such Font", "STIXGeneral", "DejaVu Serif"]
    fig, _ = _clean()
    assert pp.check(fig) == []


def test_arrow_to_a_point_is_not_text_on_data():
    fig, ax = _clean()
    ax.plot([0, 2], [3, 3])          # another series runs between label and point
    # the leader line crosses it; the text itself sits in empty space
    ax.annotate("note", xy=(1.5, 2.25), xytext=(0.2, 3.8),
                arrowprops=dict(arrowstyle="-", lw=0.6))
    assert pp.check(fig) == []


def test_missing_glyph_is_flagged():
    pp.set_style("icml")
    fig, ax = plt.subplots(figsize=pp.figsize("icml", "half"))
    ax.set_title("missing \u0378", fontfamily="DejaVu Serif")  # Unassigned code point in the bundled test font.
    issues = pp.check(fig)
    plt.close(fig)
    assert any("glyph" in i for i in issues), issues

"""Every gallery figure is a worked example the skill points to: it must pass
pp.check with no problems."""
import matplotlib.pyplot as plt
import numpy as np
import pytest

import cvd_preview
import gallery
import paperplots as pp


@pytest.mark.parametrize("name", list(gallery.FIGURES))
def test_gallery_figure_is_clean(name):
    fig, _ = gallery.FIGURES[name]()
    try:
        assert pp.check(fig) == []
    finally:
        plt.close(fig)


def test_cvd_simulation_keeps_greys_and_shape():
    img = np.random.default_rng(0).random((4, 5, 3))
    views = cvd_preview.simulate(img)
    assert len(views) == 5
    grey = np.full((2, 2, 3), 0.5)
    for v in cvd_preview.simulate(grey).values():   # neutral stays neutral
        assert np.allclose(v, 0.5, atol=0.01)
    assert all(v.shape == img.shape for v in views.values())

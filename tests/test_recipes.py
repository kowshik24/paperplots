"""Every recipe in the catalog runs and passes pp.check: they are what the
skill copies from, so they must be clean."""
import builtins
import functools
import sys

import matplotlib.pyplot as plt
import pytest

from conftest import SKILL

sys.path.insert(0, str(SKILL / "recipes"))
import render  # noqa: E402

RECIPES = render.load()

# zip() in recipe code must never drop data silently: a label list one short
# shifts every value after it (it happened: 15 weights for 14 tokens).
for _m in {r["fn"].__module__ for r in RECIPES.values()}:
    sys.modules[_m].zip = functools.partial(builtins.zip, strict=True)


@pytest.mark.parametrize("key", list(RECIPES))
def test_recipe_is_clean(key):
    r = RECIPES[key]
    for m in r["needs"]:
        pytest.importorskip(m)
    if r["kind"] == "table":
        tex = r["fn"]()
        assert tex.count(r"\begin{tabular}") == 1 and r"\bottomrule" in tex
        return
    fig = render.build(r)
    try:
        assert render.pp.check(fig) == []
    finally:
        plt.close(fig)


def test_catalog_lists_every_recipe():
    text = (SKILL / "references" / "catalog.md").read_text()
    sections = text.split("\n## ")
    for key, r in RECIPES.items():
        module, name = key.split(".", 1)
        block = next((s for s in sections if f"`{module}.py`" in s), "")
        assert f"`{name}`" in block, f"{key} missing from catalog.md"

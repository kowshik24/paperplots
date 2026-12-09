"""Recipe registry: every chart in catalog.md is a function here.

A recipe takes a matplotlib Figure (already sized), draws one complete
example with placeholder data, and returns nothing. Table recipes take no
figure and return LaTeX. Copy the body into figures/make_<name>.py and swap
in your real results.
"""
RECIPES = {}


def recipe(title, width="half", aspect=0.75, needs=(), kind="figure"):
    """width: "half" (one column) or "full" (text width) of the venue."""
    def deco(fn):
        key = f"{fn.__module__}.{fn.__name__}"
        RECIPES[key] = dict(fn=fn, title=title, width=width, aspect=aspect,
                            needs=tuple(needs), kind=kind,
                            section=fn.__module__)
        return fn
    return deco

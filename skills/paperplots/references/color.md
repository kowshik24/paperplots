# Colour

## Roles, not decoration
| Role | Colour | Constant |
|---|---|---|
| Proposed method | one saturated blue | `pp.FOCAL` `#4E62D9` |
| Our earlier version / ablations of ours | lighter tint of FOCAL | `pp.lighten(pp.FOCAL, 0.5)` |
| External baselines | greys, then warm creams | `pp.BENCHMARK[2:]` |
| Reference lines (human, chance, prior SOTA) | dark red dashed, or `pp.NEUTRAL` | `pp.reference_line` |
| Many equal series (no "ours") | Okabe–Ito | `pp.OKABE_ITO` |
| Two conditions | pastel fills with darker outlines | `pp.PASTEL_PAIR`, `pp.PASTEL_EDGE` |
| Ordered levels (compute budget, model size) | light → dark of one hue | `pp.sequential(n)`; `lo=0.5` if the colours also colour text |
| Lines for greyscale print (IEEE) | black/grey + four line styles | `pp.set_style(..., palette="bw")` |
| Other colour-blind-safe sets | Paul Tol | `palette="bright"`, `"vibrant"`, `"muted"`, `"high-contrast"`; lists `pp.TOL_*` |

Fix the mapping once per paper (`figures/common.py`) and reuse it.

## Colour maps
- Sequential (magnitude, counts, accuracy): `viridis`, `cividis`, `Blues`,
  `Reds`. Perceptually uniform, fine in greyscale.
- Diverging (signed change around a meaningful centre): `RdBu`, `PuOr`,
  with `annotated_heatmap(center=0)`. If all values have one sign, use a
  sequential map (`center=None`), or half the colour map is wasted.
- Never `jet` / `rainbow`: false boundaries, unreadable in greyscale.
- Categorical data never on a continuous map.

## Accessibility (~8 % of men have a colour-vision deficiency)
- Do not rely on red vs green alone. Add a second cue: marker shape,
  line style, hatch, or a direct label.
- Check every figure: `python scripts/cvd_preview.py fig.png` writes a
  side-by-side of normal, deuteranopia, protanopia, tritanopia and
  greyscale. Every series must still be separable in every panel.
- Text on coloured cells switches to white on dark fills
  (`annotated_heatmap` does this from luminance).

## Limits
- At most ~6 distinguishable categorical colours on one axes. Beyond that,
  group into small multiples or label directly.
- Light colours (`#DCDCDC`, `#F4EAD3`) vanish on thin lines; use them only
  for fills.

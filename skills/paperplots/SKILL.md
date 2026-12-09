---
name: paperplots
description: Make publication-quality plots and result tables for research papers (NeurIPS, ICML, ICLR, CVPR, ACL, IEEE, arXiv, Nature, Science, PNAS) with matplotlib, sized to the venue's column width, in the paper's font, with the proposed method emphasised and honest uncertainty. Use whenever someone wants a figure from experimental results for a paper, thesis, rebuttal or poster: benchmark bars, win rates, rankings with CIs, training curves with seed bands, scaling laws, Pareto plots, ablation heatmaps, distributions (raincloud, violin, ridgeline, ECDF), ROC/PR, calibration, pass@k, embeddings (t-SNE/UMAP), attention/confusion matrices, saliency maps, qualitative image grids, Sankey/UpSet, survival, volcano, forest and ratio-panel plots, multi-panel layouts, LaTeX booktabs/ablation tables, or to fix or review a paper figure. Not for architecture/pipeline diagrams.
---

# paperplots

Turn results into figures that look like they came from a top-venue paper,
and prove it before handing them over: every figure is rendered, checked by
code, and looked at.

## Files in this skill
- `paperplots.py`: the library (style, helpers, `check`). Single file, vendored into the user's project.
- `examples/gallery.py` + `gallery/*.png`: nine polished, full-size worked examples.
- `recipes/sNN_*.py` + `gallery/catalog/sNN_*.png`: a tested recipe for ~200 chart and table types in 25 sections (bars, distributions, lines, scaling, scatter, matrices, embeddings, evaluation, interpretability, qualitative, sets, flows, parts, field-specific, layouts, tables, time and order, more bars and parts, many dimensions, model checks, signals, biology and medicine, physics, systems, ML-specific). `catalog.md` also maps other chart names to recipes and lists charts to avoid. Look at the section's contact sheet, copy the function.
- `references/`: read on demand.
  - `archetypes.md`: claim → figure type → helper. **Read before choosing a chart.**
  - `catalog.md`: every chart type → its recipe and the rule that makes it good.
  - `principles.md`: what makes top figures work (emphasis, consistency, truthful axes).
  - `venues.md`: widths, fonts, sizes per venue; how to measure `\textwidth`.
  - `uncertainty.md`: std vs SEM vs CI, seeds, bootstrap, caption wording.
  - `color.md`: colour roles, colour maps, colour-blind safety.
  - `latex.md`: including PDFs at natural size, captions, project layout.
  - `critique-checklist.md`: the visual review after rendering.
- `scripts/cvd_preview.py`: colour-blind + greyscale side-by-side of a PNG.

## Workflow

### 1. Pin down three things (ask only if not inferable)
- **Claim**: one sentence the figure must prove ("Ours reaches AdamW's final loss in half the steps").
- **Venue and slot**: venue key from `pp.VENUES` and `full` / `half` width. If the user has the LaTeX source, measure (`venues.md`).
- **Data**: the real results file (CSV/JSON/logs). Never invent numbers. If none exist, say so and use clearly labelled placeholder data only if the user asks for a mock-up.

### 2. Choose the figure
Read `references/archetypes.md`, pick the row matching the claim, open the
referenced gallery PNG to see the target. If the chart type is not there,
or the user names one, find it in `references/catalog.md`, open its
contact sheet `gallery/catalog/<section>.png`, and start from the recipe
function in `recipes/<section>.py` (placeholder data: replace every
number). One claim per figure; split competing claims into panels.

### 3. Set up the project once
```bash
mkdir -p figures && cp <this skill's directory>/paperplots.py figures/
```
Create `figures/common.py` holding the style call and one colour per method
for the whole paper (`principles.md` §4):
```python
import paperplots as pp
pp.set_style("icml")                       # venue key; font follows the venue
COLORS = {"Ours": pp.FOCAL, "Ours (prev.)": pp.lighten(pp.FOCAL, 0.5),
          "Baseline A": pp.BENCHMARK[2], "Baseline B": pp.BENCHMARK[4]}
```

### 4. Write one script per figure
`figures/make_<name>.py`: load raw results → plot → `pp.save`. Skeleton:
```python
import matplotlib.pyplot as plt
import paperplots as pp
from common import COLORS

fig, ax = plt.subplots(figsize=pp.figsize("icml", "half", aspect=0.75))
...                                        # helpers below or plain matplotlib
ax.set_xlabel("Training tokens"); ax.set_ylabel("Accuracy (%)")
ax.set_title("Faster to high accuracy")    # takeaway, not "X vs Y"
pp.save(fig, "figures/fig_tokens")         # .pdf + .png, then runs pp.check
```

### 5. Render, check, look, fix (loop, max 3 rounds)
1. Run the script. `pp.save` prints every problem `pp.check` finds: overlapping text, text below the venue minimum at print size, saved width ≠ designed width, annotations or legends on top of data, missing fonts, Type 3 fonts. **Fix all of them.**
2. Open the PNG with the Read tool and go through `references/critique-checklist.md`.
3. Run `python <skill dir>/scripts/cvd_preview.py figures/fig.png` and look at the result: every series must stay distinguishable. If two merge, add a line style / marker / direct label.
4. Fix and re-render. After 3 rounds, report what is still imperfect instead of looping.

### 6. Deliver
- The PDF (for LaTeX) and PNG paths, and the script.
- A LaTeX snippet at natural size (`latex.md`) and a draft caption: bold takeaway, what is plotted, n seeds and what the bands/bars are.
- Any judgement calls you made (zoomed axis, dropped series, log scale).

## Hard rules
- **Never alter, drop, or invent data** to make a figure look better. Missing values stay missing.
- **Emphasis never lies**: bold marks the best value even when it is not ours; bars start at zero or at a stated reference.
- **No wasted space**: dots, lines and points zoom to the data (plus room for brackets and labels, nothing more); only bars must include zero. The figure is as short as the data allow.
- Width from `pp.figsize(venue, ...)`; never rescale in LaTeX. Nothing below the venue's minimum font size.
- Uncertainty shown and explained whenever there are seeds or samples.
- Same method → same colour everywhere in the paper.
- Diverging colour map only around a meaningful centre; otherwise sequential.
- No pies, 3D, radar charts, rainbow/jet, or dual y-axes without a strong reason.

## Library reference (`import paperplots as pp`)
| Function | Use |
|---|---|
| `set_style(venue, font=None, sizes=None, usetex=False, grid=False, palette="okabe")` | global rcParams: fonts, 3 sizes, open frame, Type 42; `palette`: `bright`/`vibrant`/`muted`/`high-contrast` (Paul Tol), `bw` (greyscale print) |
| `figsize(venue, width="full"\|"half"\|fraction, aspect=0.618)` | `(w, h)` inches |
| `grouped_bars(ax, groups, series, focal=, sublabels=, annotate=, baseline=, hatch_all=, colors=)` | benchmark bars; focal hatched; best bold |
| `line_with_band(ax, x, runs, label, color, band="std"\|"sem"\|"minmax", focal=)` | mean over seeds + band; `runs` is (seeds, len(x)) |
| `label_line_ends(ax, lines)` | names at line ends instead of a legend; call last |
| `reference_line(ax, y, label)` | dashed human / chance / prior-SOTA line |
| `annotated_heatmap(ax, M, rows, cols, cmap=, center=0\|None, fmt=, bold_mask=)` | values in cells; `center=None` = sequential |
| `pareto_front(x, y)` | indices on the frontier |
| `identity_scatter(ax, x, y, text=)` | y = x checks (calibration, conservation) |
| `ramp_hist(ax, data, bins, log=True)` | histogram shaded by value |
| `win_tie_loss(ax, opponents, win, tie, loss)` | head-to-head 100 % bars, Win/Tie/Loss written above the top row |
| `dot_ci(ax, names, mean, lo, hi, focal=, higher_better=, ref=)` | ranking or forest plot: dot + CI whisker, best on top |
| `delta_bars(ax, names, delta)` | per-task gain vs baseline, sorted, gains FOCAL / losses grey |
| `dumbbell(ax, names, before, after, labels=)` | paired change per item, sorted by change |
| `reliability_diagram(ax, confidence, correct, n_bins=10)` → ECE | calibration bars + diagonal + hatched gap |
| `raincloud(ax, data, labels, focal=)` | half violin + median/IQR box + all raw points |
| `sig_bracket(ax, x1, x2, y, "p < 0.01")` | significance bracket; call after setting ylim |
| `bootstrap_ci(x, n=10_000, stat=np.mean)` → (lo, hi) | percentile bootstrap CI over items |
| `sequential(n, cmap="Blues")` | n light→dark colours for ordered series |
| `booktabs_table(rows, cols, mean, std=, higher_better=, highlight_row=, groups=, cell_cmap=)` | LaTeX table: best bold, 2nd underlined, ties shared, NaN → "--"; `cell_cmap` shades cells by rank |
| `ablation_table(components, on, cols, scores)` | LaTeX ablation table with a ✓ column per component |
| `sparkline(values, stem)` → LaTeX | tiny line PDF for a table cell |
| `beeswarm(ax, data, labels, focal=)` | every point, packed without overlap |
| `ratio_axes(fig, ratio=3)` → (ax, ax_ratio) | main plot over a ratio/residual strip (HEP style) |
| `broken_axis(fig, top_ylim, bottom_ylim)` → (top, bottom) | skip an empty y range (lines only, never bars) |
| `marginal_axes(fig)` → (ax, top, right) | scatter with edge histograms |
| `zoom_inset(ax, bounds, xlim, ylim)` → inset | magnified detail with source box and connectors (plots or images) |
| `squarify(sizes, x, y, w, h)` → rects | treemap layout |
| `roc_curve(y, s)` → fpr, tpr, auc; `pr_curve(y, s)` → rec, prec, ap | ROC / PR with ties handled like scikit-learn |
| `pass_at_k(n, c, k)` | unbiased pass@k (Chen et al. 2021) |
| `kaplan_meier(time, event)` → t, S, lo, hi | survival curve with log-log Greenwood CI |
| `critical_difference(scores)` → avg ranks, CD | Nemenyi critical difference (Demšar 2006) |
| `performance_profile(costs, taus)` | Dolan–Moré profile; `np.inf` = failed |
| `power_law_fit(x, y)` → (a, b) | y = a·x^b fitted in log-log |
| `kde(x, grid)`, `qq_points(x)` | density curve; normal Q-Q coordinates |
| `panel_letter(ax, "a")`, `goodness_cue(ax, "lower is better")`, `k_axis(ax, "x")` | panel letters, ↑/↓ cue, 1k/1M/1B ticks |
| `lighten(c, amt)`, `desaturate(c, amt)` | tints for related variants |
| `save(fig, stem, formats=("pdf","png"))` → list of problems | write files, run checks |
| `check(fig)` → list of problems | the checks alone |

Palettes: `FOCAL`, `NEUTRAL`, `BENCHMARK`, `OKABE_ITO`, `TOL_BRIGHT`, `TOL_VIBRANT`, `TOL_MUTED`, `TOL_HIGH_CONTRAST`, `PASTEL_PAIR`/`PASTEL_EDGE`.
Venues: neurips, iclr, icml, cvpr, acl, aaai, aistats, uai, eccv, ieee, acm, arxiv, nature, science, pnas, slide.
Style without the library: `plt.style.use("<skill dir>/neurips.mplstyle")`.

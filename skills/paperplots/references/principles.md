# What top-tier paper figures have in common

Distilled from figures readers remember (scaling-law plots, benchmark bar
charts in model reports, Nature multi-panel figures) and from Nature
Methods' "Points of View" column. Each rule says what to do and why.

## 1. One figure, one claim
Write the claim as a sentence before writing code: "Our optimizer reaches
the baseline's final loss in half the steps." Every design choice then
answers: does this make that sentence easier to see?
- The panel title (or caption's first sentence) states the takeaway, not
  the axes: "Lower loss at every step", not "Validation loss vs. steps".
- If two claims compete, make two panels or two figures.

## 2. Design at print size
- Width = the real column or text width (`pp.figsize`). Never rescale in LaTeX.
- Three font sizes: labels/titles, legend/annotations, ticks. Same sizes in
  every figure of the paper. Nothing below the venue minimum (6 pt; 5 pt
  for Nature/Science).
- Lines 1–1.5 pt for data, 0.5–0.8 pt for axes and references. Hairlines
  (<0.25 pt) can vanish in print.

## 3. Emphasis hierarchy
- The proposed method is the one saturated colour (`pp.FOCAL`), drawn on
  top, slightly thicker, optionally hatched. Baselines are greys or muted
  tones. The eye should land on "ours" first.
- Emphasis must not lie: bold the *best* value, not "ours" when it loses.
  Highlight with colour, never by hiding a stronger baseline.
- Sort when order carries no meaning (bars by value, rows by effect size).

## 4. Consistency across the paper
- Define `COLORS = {"Ours": pp.FOCAL, "AdamW": ..., ...}` once in a shared
  `figures/common.py` and reuse it in every figure. A method keeps its
  colour, marker and line style throughout.
- Same metric, same axis range and units everywhere it appears.
- Same order of methods in every legend, table and plot.

## 5. Label the data, not a legend
- Put names at the line ends (`pp.label_line_ends`) or next to points.
- If a legend is needed: frameless, outside or above the data, one row if
  it fits, in the same order as the data appear.
- Axis labels carry units: "Latency (ms)", "Tokens (B)". Use k/M/B ticks
  (`pp.k_axis`) instead of 1e9 offsets.
- Say which direction is good: `pp.goodness_cue(ax, "lower is better")`
  or ↑/↓ in table headers.

## 6. Honest uncertainty
See `uncertainty.md`. Short version: say what the band or bar is (std,
SEM, 95 % CI, min–max) and over how many seeds, in the caption. Show raw
points when n ≤ 10.

## 7. Small multiples over clutter
- More than 4–5 lines on one axes is a tangle: split into panels with
  `sharex/sharey`, keep the focal method in every panel.
- Share axes when panels are compared; drop repeated tick labels
  (`tick_params(labelleft=False)`), keep one axis label per row/column.
- Panel letters: bold lowercase **a**, **b**, **c** (`pp.panel_letter`),
  aligned in a row.

## 8. Remove ink that carries nothing
- Open frame (left and bottom spines), outward ticks, no box around the
  legend, light horizontal grid only when readers read off values.
- No 3D bars, no shadows, no gradients, no pie charts, no dual y-axes unless
  the two quantities share a cause and readers need both.
- Avoid radar charts: area depends on axis order. Use a dot plot or table.

## 9. Truthful axes
- Bars start at zero (or at a meaningful reference such as 50 % win rate,
  chance, or the baseline: `grouped_bars(baseline=...)`).
- Lines and dot plots may zoom; make the zoom obvious.
- Use log scale when the data span decades or the claim is a power law;
  label it ("ms, log").
- Diverging colour maps only when there is a meaningful centre (0, chance);
  otherwise sequential.

## 10. Output
- Vector PDF for the paper, fonts embedded as TrueType (Type 42), PNG for
  slides and README. Raster only for images and dense scatters
  (`rasterized=True` on that artist alone).
- Text in the figure matches the paper font (Times for most ML venues,
  Computer Modern for plain arXiv, Helvetica for journals).
- The figure is reproducible: one script per figure, reading the raw
  results file, committed next to the paper.

## 11. Lessons borrowed from other traditions
- **Newsrooms** (BBC, NYT, WSJ via R. Francis, *Elegant scientific
  graphs*): text in dark grey, not black (`pp.TEXT`); gridlines, if any,
  ~20 % grey; few hues used the same way in every figure; with few
  points show the points, not a box; sort categories (and the segments of
  stacked bars) by size so the change of interest is visible; grey out
  context, colour the subject; a pretty figure that does not say one
  thing has failed.
- **Particle physics** (ROOT): data as black points with √N error bars
  over filled stacked predictions; a ratio strip underneath sharing x,
  with a line at 1 and the prediction's uncertainty as a grey band
  (`pp.ratio_axes`, recipe `ratio_panel`); every fit shows its parameters
  on the plot; "each plot should contain a message".
- **Style packages** (SciencePlots, tueplots): size the figure to the
  venue's width and set fonts once for the whole paper; Paul Tol palettes
  are colour-blind safe (`set_style(palette="bright"|"vibrant"|"muted"|
  "high-contrast")`); for greyscale print give every line its own style
  as well as its own grey (`palette="bw"`, the IEEE habit).

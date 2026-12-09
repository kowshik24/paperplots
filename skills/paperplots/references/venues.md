# Venue geometry and type

Design every figure at the width it will print. If LaTeX rescales a figure,
its fonts and lines rescale with it, so 7 pt text on a 7 in figure placed in
a 3.25 in column prints at 3.25 pt: unreadable.

**Always confirm against the actual template.** Put this in the paper body
once and compile:

```latex
\showthe\textwidth \showthe\columnwidth   % printed in the .log, in pt
% or typeset it:  \the\linewidth          % 72.27 pt = 1 in
```

Templates change between years; the numbers below are the usual values.

## Keys in `pp.VENUES`

`full` = the full text block (`figure*` in two-column layouts),
`half` = one column in two-column layouts, or a side-by-side subfigure in
one-column layouts. Inches. `sizes` = (labels, legend, ticks) in pt.

| key | layout | full | half | font | sizes | min pt |
|---|---|---|---|---|---|---|
| `neurips` | 1-col | 5.5 | 2.7 | Times (serif) | 9/8/7 | 6 |
| `iclr` | 1-col | 5.5 | 2.7 | Times | 9/8/7 | 6 |
| `icml` | 2-col | 6.75 | 3.25 | Times | 9/8/7 | 6 |
| `cvpr` | 2-col | 6.875 | 3.25 | Times | 9/8/7 | 6 |
| `acl` | 2-col, A4 | 6.3 | 3.03 | Times | 9/8/7 | 6 |
| `aaai` | 2-col | 7.0 | 3.3 | Times | 9/8/7 | 6 |
| `ieee` | 2-col | 7.16 | 3.5 | Times | 8/7/6 | 6 |
| `acm` | 2-col | 7.0 | 3.33 | Linux Libertine → use serif | 8/7/6 | 6 |
| `arxiv` | 1-col, 1 in margins | 6.5 | 3.2 | Computer Modern (`font="cm"`) | 9/8/7 | 6 |
| `nature` | 89 / 183 mm | 7.2 | 3.5 | Helvetica/Arial (sans) | 7/6/6 | 5 |
| `science` | 1 / 3 col (5.7 / 18.4 cm) | 7.24 | 2.24 | Helvetica (sans) | 7/6/6 | 5 |
| `pnas` | 8.7 / 17.8 cm | 7.0 | 3.42 | Helvetica (sans) | 8/7/6 | 6 |
| `slide` | 16:9 | 13.33 | 6.4 | sans | 20/19/18 | 14 |

Notes
- Plain `\documentclass{article}` without `geometry` has a 4.8 in text
  block, not 6.5 in: measure it. Use `figsize(venue, width=0.73)` or pass an
  explicit `(w, h)`.
- Science's two-column width is 12.1 cm (4.76 in): `figsize("science", 4.76/7.24)`.
- Cell Press: 85 / 114 / 174 mm. Elsevier: 90 / 140 / 190 mm. PLOS: max
  7.5 in wide. Pass these as an explicit `(w, h)` tuple with `set_style("nature")`.
- Journals (Nature, Science, Cell, PNAS) want sans-serif text, lowercase
  bold panel letters (**a**, **b**) and usually 5–7 pt text. ML conferences
  use the body serif; match it so figures read as part of the page.
- Heights: there is no rule except the page, and page space is scarce.
  Make figures as short as the data allow (log-log scaling plots ≈ square;
  time series wide). A full-width ML figure is typically 0.30–0.45 × width
  tall; a single-column figure 0.6–0.8 × width. A taller figure must earn
  it with content, not empty bands.

## Placing the PDF so nothing rescales

```latex
\begin{figure}[t]
  \centering
  \includegraphics{figures/fig_benchmark.pdf}   % natural size: no width=
  \caption{...}\label{fig:benchmark}
\end{figure}
```

`pp.save` warns if the saved PDF is not the width you asked for (for example
when a legend or label sticks out and `bbox_inches="tight"` widens the page).
Fix the layout instead of adding `width=\linewidth`, which would shrink the text.

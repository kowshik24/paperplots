# Getting figures into the paper

## Include at natural size
```latex
\begin{figure}[t]
  \centering
  \includegraphics{figures/fig_scaling.pdf}
  \caption{\textbf{Loss follows a power law in compute.} Points: final
    validation loss of 9 runs; dashed: fit $L = 1.7 + 9.0\,C^{-0.155}$.}
  \label{fig:scaling}
\end{figure}
```
- No `width=` when the PDF was made at the right width (`pp.figsize`).
  `width=\linewidth` is harmless only if the sizes already match.
- Two-column venue, full-width figure: `figure*` with a `full` figure.
- Side-by-side in a one-column venue: two `half` figures in `subfigure`s
  (`\usepackage{subcaption}`), or better one `full` figure with two axes
  and panel letters, so fonts and alignment are guaranteed equal.

## Caption pattern (what top papers do)
1. **Bold first sentence = the takeaway** (same as the panel title idea).
2. What is plotted: marks, bands, n seeds, what error bars are.
3. Anything needed to read it: "higher is better", dataset, setting.
Keep panel-specific notes as "(a) ... (b) ...".

## Fonts that match the text
- `set_style(font="serif")` → Times (NeurIPS / ICML / ICLR / CVPR / ACL use
  Times-like bodies).
- `font="cm"` → Computer Modern for plain `article` / arXiv.
- `font="sans"` → Helvetica / Arial for Nature, Science, PNAS, slides.
- Exact match including math: `set_style(usetex=True)` (needs a LaTeX
  install, slower). Default mathtext (STIX) is close to Times.
- `pp.check` warns when a requested font is missing and matplotlib fell
  back to DejaVu, which looks visibly wrong next to Times.

## Tables
`pp.booktabs_table(...)` returns a complete `table` environment. Needs
`\usepackage{booktabs,xcolor,colortbl}`. Write it to `tables/*.tex` and
`\input{}` it, so re-running the script updates the paper.

## Reproducibility layout
```
figures/
  common.py          # set_style call, COLORS per method, shared helpers
  paperplots.py      # vendored copy of the library (pinned with the paper)
  make_fig1.py ...   # one script per figure: read results -> plot -> pp.save
  fig1.pdf fig1.png
results/             # raw numbers the scripts read (csv / json)
```

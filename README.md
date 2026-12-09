# paperplots

[![tests](https://github.com/kowshik24/paperplots/actions/workflows/tests.yml/badge.svg)](https://github.com/kowshik24/paperplots/actions/workflows/tests.yml)

A Claude Code skill (and a single-file matplotlib library) for making
research-paper figures that look like they came from a top venue, and
proving they are print-ready before you submit.

![benchmark bars](skills/paperplots/gallery/fig1_benchmark_bars.png)

What it gives Claude:

- **A workflow**: pin down the claim, venue and data → pick the right chart
  for the claim → write one script per figure → render, check, look, fix →
  hand over the PDF, a LaTeX snippet and a draft caption.
- **A library** (`paperplots.py`): venue-sized figures (NeurIPS, ICML, ICLR,
  CVPR, ACL, AAAI, IEEE, ACM, arXiv, Nature, Science, PNAS), the paper's
  font, three font sizes, the proposed method emphasised. Helpers for
  benchmark bars, win/tie/loss bars, ranking/forest dot plots with CIs,
  seed bands, isoFLOP colours, Pareto fronts, per-task gain bars, dumbbells,
  reliability diagrams, rainclouds, significance brackets, bootstrap CIs,
  annotated heatmaps and booktabs tables; estimators for ROC/PR, pass@k,
  Kaplan–Meier, critical-difference ranks, performance profiles and power
  laws; layouts for ratio panels, broken axes, zoom insets, marginal plots
  and beeswarms; heat-coloured, ablation and sparkline tables. Nine gallery
  figures show them.
- **A chart catalog**: ~125 chart and table types in 16 sections, each a
  tested recipe (`recipes/`) with a contact sheet per section
  (`gallery/catalog/`) and the rule that makes it good
  (`references/catalog.md`). Method diagrams are deliberately left out.
- **Automatic checks** on every `pp.save`: overlapping text, text below the
  venue's minimum size at print, a saved PDF wider or narrower than designed
  (which LaTeX would rescale), labels or legends sitting on data, fonts that
  silently fell back to DejaVu, Type 3 fonts.
- **A colour-blind preview** (`scripts/cvd_preview.py`): deuteranopia,
  protanopia, tritanopia and greyscale side by side.
- **References** distilled from how strong papers make figures: claim → chart
  table, design principles, uncertainty, colour, venue geometry, LaTeX.

## Install

```bash
# as a plugin (from a clone or the GitHub repo)
/plugin marketplace add kowshik24/paperplots
/plugin install paperplots@paperplots

# or as a personal skill
ln -s "$PWD/skills/paperplots" ~/.claude/skills/paperplots
```

Needs Python with `matplotlib>=3.8` and `numpy`.

## Use

Ask Claude for a figure from your results, for example:
"Make an ICML half-column figure of validation loss vs steps from
`results/curves.csv`, ours vs AdamW and Lion, 5 seeds."

Or use the library directly:

```python
import matplotlib.pyplot as plt
import paperplots as pp

pp.set_style("neurips")
fig, ax = plt.subplots(figsize=pp.figsize("neurips", "full", aspect=0.4))
pp.grouped_bars(ax, ["MMLU", "GSM8K"], {"Ours": [76.1, 81.0],
                                        "Baseline": [77.6, 70.2]}, focal="Ours")
issues = pp.save(fig, "fig_benchmark")   # writes .pdf/.png, prints problems
```

## Layout

```
.claude-plugin/          plugin + marketplace manifests
skills/paperplots/
  SKILL.md               workflow and rules Claude follows
  paperplots.py          the library (copied into your project's figures/)
  neurips.mplstyle       the same style without the library
  references/            design guidance, read on demand
  scripts/cvd_preview.py colour-blind / greyscale preview
  examples/gallery.py    worked examples -> gallery/*.png
  recipes/               one tested recipe per chart type -> gallery/catalog/*.png
tests/                   pytest suite (run by .github/workflows/tests.yml)
evals/                   end-to-end evals in headless Claude Code sessions
```

## Develop

```bash
pip install -r requirements.txt
pytest -q                                   # every gallery figure and recipe passes pp.check
python skills/paperplots/examples/gallery.py
python skills/paperplots/recipes/render.py  # contact sheets (optional: scipy)
```

CI runs the tests on the oldest (Python 3.10, matplotlib 3.8) and latest
supported versions.

### Evals

`evals/` runs realistic requests in fresh headless Claude Code sessions,
with and without the plugin, and grades them (skill triggered, PDF width
matches the venue, no Type 3 fonts, LaTeX snippet delivered). Costs real
usage, about $1 per run. Latest results: `evals/RESULTS.md`.

```bash
python evals/run_evals.py run   --out /tmp/pp-evals
python evals/run_evals.py grade --out /tmp/pp-evals
```

All numbers in the gallery are synthetic and model names are placeholders.

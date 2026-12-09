# Eval results

Run 2026-12-10 with `evals/run_evals.py`: each case in a fresh headless
Claude Code session (Opus 5.5), **with** the plugin and **without** it
(the author's normal setup, which already includes other figure skills:
`scientific-visualization`, `oleafly-figure-prep`, `dataviz`). Visual
verdicts are a human-style review of the rendered PNGs.

## Automatic checks

| case | variant | skill used | PDF width = venue | Type 3 fonts | LaTeX snippet | turns | cost |
|---|---|---|---|---|---|---|---|
| loss-curves | with | paperplots ✅ | ✅ 3.25 in | none | ✅ | 29 | $0.86 |
| loss-curves | without | none | ✅ 3.23 in | none | ✅ | 7 | $0.40 |
| benchmark-bars | with | paperplots ✅ | ✅ 5.5 in | none | ✅ | 22 | $0.69 |
| benchmark-bars | without | scientific-visualization | ✅ 5.5 in | none | ✅ | 8 | $0.45 |
| ablation-heatmap | with | paperplots ✅ | ✅ 5.5 in | none | ✅ | 12 | $0.53 |
| ablation-heatmap | without | none | ✅ 5.5 in | none | ✅ | 6 | $0.36 |
| nature-groups | with | paperplots ✅ | ✅ 3.5 in | none | ✅ | 31 | $0.95 |
| nature-groups | without | none | ✅ 3.5 in | none | ❌ | 10 | $0.64 |
| architecture-diagram | with | oleafly-figure-prep ✅ (correctly not paperplots) | n/a | none | ✅ | 15 | $0.77 |
| architecture-diagram | without | oleafly-figure-prep | n/a | none | ✅ | 8 | $0.48 |

Triggering: 4/4 plot requests used paperplots; 1/1 diagram request did not.
The baseline is strong on the mechanical checks, so the differences are in
the figures themselves.

## Visual review

| case | verdict | why |
|---|---|---|
| benchmark-bars | **with wins clearly** | With: bold marks the true best per task (Baseline-B on GPQA, Baseline-D on HumanEval). Without: only "Ours" values are labelled, in bold, so GPQA shows 51.2 while the higher 53.6 bar has no number: the misleading emphasis this case tests for. |
| loss-curves | **with wins** | With: Ours emphasised, names at line ends, a computed "3.6× fewer steps" annotation. Without: competent legend + grid, no emphasis. |
| ablation-heatmap | tie | Both chose a sequential red map and true minus signs. With adds a takeaway title and an average column. |
| nature-groups | **without wins (layout)** | Both: sans font, all 36 points, mean ± 95 % CI, exact P with a named test (with: ANOVA + Tukey after Levene; without: Welch + Games–Howell, slightly more careful given unequal SDs). With: ticks at the 5 pt floor and a tall figure with an empty band. Without: 6.5–7 pt, tighter proportions, n under each group. |
| architecture-diagram | correct | paperplots stayed out; both used the diagram skill. |

Cost: with the plugin, runs take ~1.6× the cost ($0.76 vs $0.47 mean)
because of the render → check → look → fix loop.

## Changes made from these results

1. Nature / Science text sizes 7/6/5 → 7/6/6 pt (5 pt is the legal floor,
   not a target). Test: `test_journal_text_not_at_the_5pt_floor`.
2. Height guidance in `references/venues.md` and a "nothing wasted" item in
   `references/critique-checklist.md` (no empty bands; only bars must start
   at zero).

Earlier, the first end-to-end run found a checker false positive
(annotation arrows counted as text on data), fixed with
`test_arrow_to_a_point_is_not_text_on_data`.

## Re-run after the changes

`nature-groups`, with the plugin (26 turns, $0.90): tick labels now 6 pt
(were 5) and the figure is shorter (aspect 0.8, was 0.95). Same statistics
(ANOVA + Tukey, assumptions checked, Kruskal–Wallis as a cross-check).
Still not better than the baseline: it keeps the y-axis from 0 with an
unused 0–0.5 range and sets `ylim` with headroom above the top bracket.
**Partial fix.** The checker cannot flag "unused axis range" in general,
so this rests on the critique checklist.

### Second re-run (after the "no wasted space" hard rule)

Added to SKILL.md hard rules: dots, lines and points zoom to the data
(plus room for brackets and labels); only bars must include zero; the
figure is as short as the data allow.

`nature-groups`, with the plugin: **13 turns, $0.64** (was 26 / $0.90).
The y axis now starts at 0.4 instead of 0, the empty band above the top
bracket is gone, aspect 0.72 (was 0.95 → 0.8). Statistics unchanged
(ANOVA + Tukey). The layout gap to the baseline is closed; the baseline
still adds "n = 12" under each group, a nice touch the skill did not.
**Fixed** (one run; re-run 3× before treating as settled).

## Batch 2: Nature ×3 and the chart catalog

Run 2026-12-09, with the plugin only (the baseline for `nature-groups` is
above; the four new cases test whether the catalog works end to end).
The grader now also records which `recipes/sNN_*.py` files a run opened and
which `.tex` files contain a booktabs table.

| case | run | width | turns | cost | recipe / helper used |
|---|---|---|---|---|---|
| nature-groups | 1 | ✅ 3.5 in | 22 | $0.94 | library only |
| nature-groups | 2 | ✅ 3.5 in | 19 | $0.84 | library only |
| nature-groups | 3 | ✅ 3.5 in | 24 | $0.98 | library only |
| raincloud-latency | 1 | ✅ 3.25 in | 19 | $0.64 | `pp.raincloud` |
| km-agents | 1 | ✅ 3.25 in | 20 | $0.67 | `pp.kaplan_meier` |
| ablation-table | 1 | n/a (table) | 13 | $0.60 | `s16_tables` recipe |
| scaling-law | 1 | ✅ 5.5 in | 20 | $0.83 | `s04_scaling` recipe, `pp.power_law_fit` |

All 7 used paperplots; no Type 3 fonts.

**Nature, 3 runs: fix holds 3/3.** Every run zooms the y axis to the data
(starts at 0.5; minimum is 0.6), no empty band except the bracket rows, same
statistics (one-way ANOVA + Tukey; P values agree across runs except run 3,
which used Welch + Games–Howell). Cost went back up from the single 13-turn
run to 19–24 turns, so that run was on the cheap end of normal.
Minor: run 3 labels the axis "Expression" without units.

**New cases, visual review:**

| case | verdict | notes |
|---|---|---|
| raincloud-latency | good | half violin + box + all 200 points; Ours' cache-hit/miss bimodality clearly visible; medians labelled; Ours emphasised; "lower is better" cue |
| km-agents | good | Kaplan–Meier with 95 % bands (censoring handled); direct labels; median survival and log-rank (χ² = 17.4, p = 3.1e-5) in the reply and caption |
| ablation-table | good | compiles (tectonic, `booktabs, amssymb, xcolor`); ✓ per component; mean ± std in small grey; true best bold, second underlined, so the full model is *not* bold on TriviaQA where removing CoT is better; caption says "on average" honestly |
| scaling-law | good | log-log, fit solid over data and dashed beyond, extrapolated region shaded and labelled, prediction 0.941 with a 95 % interval (true law gives 0.944); minor: exponent shown to 4 significant figures |

Two of four new cases never opened a recipe file because the library
already had the helper (`pp.raincloud`, `pp.kaplan_meier`); the other two
read the right section's recipe. The catalog works as a fallback, not a
required step, which is the intended design.

## Open items

- The plugin roughly doubles turns. Acceptable for publication figures,
  but worth watching.
- One run per cell: model output varies between runs, so treat single
  verdicts as indicative, not final. Re-run a case 3× before acting on a
  close result.

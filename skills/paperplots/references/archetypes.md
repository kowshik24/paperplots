# Claim → figure type

Start from the sentence the figure must prove. Find it below, then open the
gallery PNG (if any) to see the target look and copy the matching function
in `examples/gallery.py`.

`pp.` = helper in `paperplots.py`. "plain" = no helper yet; use the sketch.

## Our method beats baselines
| Claim shape | Figure | How |
|---|---|---|
| Better on several benchmarks | grouped bars, ours hatched, values on bars | `pp.grouped_bars(focal=...)`, gallery `fig1_benchmark_bars` |
| Preferred over a reference (win rate, parity at 50 %) | bars grown from the reference | `grouped_bars(baseline=50)` + `pp.reference_line`, gallery `fig2_win_rate_vs_human` |
| Win / tie / loss vs each baseline | horizontal 100 % stacked bars, one row per opponent; win = FOCAL, tie = light grey, loss = muted warm | `pp.win_tie_loss`, gallery `fig6_preference_ranking` (a) |
| Ranking of many models with uncertainty | dot plot sorted by score, horizontal CI whiskers, ours coloured | `pp.dot_ci(focal=...)` + `pp.bootstrap_ci`, gallery `fig6_preference_ranking` (b) |
| Effect sizes across studies / subgroups (forest plot) | dot + CI per row, reference line at no effect | `pp.dot_ci(ref=0, sort=False)` (`ref=1` for ratios; log x for odds ratios) |
| Gains differ per task | sorted horizontal bars of Δ vs baseline, positive FOCAL / negative grey, zero line | `pp.delta_bars`, gallery `fig7_scaling_efficiency` (b) |
| Before vs after (fine-tuning, intervention) per item | dumbbell: two dots joined per row, sorted by change | `pp.dumbbell`, gallery `fig9_before_after` (a) |
| Results with exact numbers matter | booktabs table: best bold, second underlined, ± std small grey | `pp.booktabs_table`, gallery `table_results.tex` |

## Training, scaling, efficiency
| Claim shape | Figure | How |
|---|---|---|
| Converges faster / lower loss | mean curve over seeds with band | `pp.line_with_band`, gallery `fig3_training_curves` (a, b) |
| Follows a power law | log–log scatter + dashed fit, fitted equation on the plot | gallery `fig3_training_curves` (c) |
| Compute-optimal size (isoFLOP) | one U-curve per compute budget, sequential colours (light → dark = small → large budget), minima joined, curves labelled at their ends | `pp.sequential(n)` + `pp.label_line_ends`, gallery `fig7_scaling_efficiency` (a) |
| Better accuracy for the cost | Pareto plot: baselines grey, ours as a connected FOCAL family, dashed step frontier | `pp.pareto_front`, gallery `fig5_ablation_pareto` (b) |
| Size vs score across models | scatter, x = params (log, `pp.k_axis`), marker area ∝ another quantity only if stated in legend | plain |

## Analysis and ablation
| Claim shape | Figure | How |
|---|---|---|
| Each component contributes | heatmap of Δ vs full model, values in cells | `pp.annotated_heatmap` (`center=None` if all one sign), gallery `fig5_ablation_pareto` (a) |
| Robust to hyperparameters | 2-D sweep heatmap, best cell bold (`bold_mask`), sequential map | `pp.annotated_heatmap(center=None, fmt="{:.1f}")` |
| Predictions are calibrated | reliability diagram: accuracy per confidence bin, diagonal, hatched gap, ECE in corner | `pp.reliability_diagram` (returns ECE), gallery `fig8_calibration_distributions` (a, b) |
| A quantity is conserved / matches | identity scatter with y = x | `pp.identity_scatter`, gallery `fig4_conservation_grid` (a) |
| Where errors happen | confusion matrix, row-normalised, sequential map, values in cells | `pp.annotated_heatmap(center=None, fmt="{:.2f}")` |
| Representations separate | 2-D embedding scatter, small points (s ≤ 3), `rasterized=True`, class labels at cluster centres instead of legend | plain |

## Distributions
| Claim shape | Figure | How |
|---|---|---|
| Distribution shifts / differs | raincloud: half violin + median/IQR box + every raw point | `pp.raincloud(focal=...)`, gallery `fig8_calibration_distributions` (c) |
| Two groups differ significantly | bracket with the p-value or n.s. over the pair; name the test in the caption | `pp.sig_bracket` (after setting ylim), gallery `fig8_calibration_distributions` (c) |
| Heavy tails | histogram on log count axis, bars shaded by value | `pp.ramp_hist`, gallery `fig4_conservation_grid` (b) |
| Compare whole distributions | ECDF lines (no binning choice) | `ax.ecdf(x)` (matplotlib ≥ 3.8), gallery `fig9_before_after` (b) |

## Choosing between close options
- Few numbers (< 12): table or bars. Many: dot plot or heatmap.
- Bars only when zero (or the reference) is meaningful; otherwise dots.
- Time or ordered x: lines. Unordered categories: bars or dots, sorted.
- More than ~5 series: small multiples (`plt.subplots(1, k, sharey=True)`),
  ours repeated in each panel.
- Qualitative results (images, text samples): a grid, same crop and scale,
  columns = methods with ours last or first, zoom insets on the region that
  differs. This is a figure, not a plot; build with `imshow` + `axis("off")`.
- Architecture / pipeline diagrams are not plots: use a diagram skill
  (TikZ / draw.io), not matplotlib.
- Any other chart (survival, volcano, ROC/PR, pass@k, embeddings, Sankey,
  UpSet, ternary, ratio panels, ...): see `catalog.md`, which has a tested
  recipe for each.

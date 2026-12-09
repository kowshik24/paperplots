# Chart catalog

Every chart below has a runnable recipe in `recipes/<file>.py::<function>`:
one complete figure with placeholder data, rendered and passed through
`pp.check` by the test suite. To use one: open the section's contact sheet
`gallery/catalog/<file>.png` to see it, copy the function body into
`figures/make_<name>.py`, replace the placeholder numbers with the real
results, keep the styling. `archetypes.md` says which chart fits a claim;
this file says how each chart is done right.

Not covered on purpose: architecture, pipeline, flowchart, teaser, concept
and circuit diagrams. They are drawings, not data plots: use TikZ or a
vector editor.

Recipes render at ICML widths (`half` = 3.25 in, `full` = 6.75 in). For
another venue change `pp.set_style(...)` and `pp.figsize(...)` only.

## 1. Compare numbers — `s01_compare.py`
| Chart | Recipe | When / the rule that makes it good |
|---|---|---|
| Bar chart | `bar_chart` | one number per method; bars start at 0; ours in `FOCAL`, others grey; values on bars |
| Grouped bar | `grouped_bar` | methods × benchmarks; `pp.grouped_bars(focal=)`: ours hatched, best per group bold even when it is a baseline |
| Stacked bar | `stacked_bar` | parts of a total (error types); one hue family, values inside only where the segment fits, legend in one row above |
| Horizontal bar / leaderboard | `horizontal_bar` | long names or rankings; sort, best on top; ratio metrics only, axis from 0 (Elo and other interval scales: dots + CI, `win_rate_elo`) |
| Diverging bar | `diverging_bar` | signed difference from a reference (50 % win rate, baseline); bars grow from the reference line, sign = colour |
| Lollipop | `lollipop` | a bar with less ink, so the stem also needs a true zero; plot gains over a shared base (signed, zero line) when raw scores sit far from 0 |
| Cleveland dot plot | `cleveland_dot` | two conditions per item; faint guide line per row, hollow vs filled markers |
| Dumbbell | `dumbbell` | before/after per item; `pp.dumbbell` sorts by change |
| Slope chart | `slope_chart` | rank change between two conditions; names + values at both ends, only ours coloured |
| Bar + error bar | `bar_errorbar` | means over seeds; say what the whisker is and n (title or caption) |
| Bar + raw points | `bar_raw_points` | few seeds (n ≤ 10): show every seed over a light bar |

## 2. Distributions — `s02_distribution.py`
| Chart | Recipe | When / rule |
|---|---|---|
| Histogram | `histogram` | one distribution; mark the median; white bin edges |
| Log-scale histogram | `log_histogram` | long tails (lengths, counts): log-spaced bins **and** log x; `pp.ramp_hist` |
| Density / KDE | `density_kde` | 2–4 overlapping groups; `pp.kde`; translucent fill + solid outline |
| Box plot | `box_plot` | many groups, quartiles matter; say what whiskers mean |
| Violin | `violin` | shape matters (bimodal); add median + IQR inside |
| Strip / jitter | `strip_plot` | small n: every point plus the mean line |
| Beeswarm | `beeswarm` | small/medium n, no overlap: `pp.beeswarm` |
| Raincloud | `raincloud` | full picture: half violin + box + points, `pp.raincloud` |
| Ridgeline | `ridgeline` | many ordered distributions (layers, time); sequential colours, overlap ≤ 60 % |
| ECDF | `ecdf` | latency/error tails, comparing whole distributions; mark p95/p99; log axis gets several labelled ticks (20, 50, 100, …) |
| Q-Q plot | `qq_plot` | check normality of residuals; `pp.qq_points` + y = x |
| Error bar plot | `errorbar_plot` | mean + 95 % CI per method, no bar; `pp.bootstrap_ci` |

## 3. Lines over time or steps — `s03_lines.py`
| Chart | Recipe | When / rule |
|---|---|---|
| Line plot | `line_plot` | value vs ordered x; direct labels at line ends (`pp.label_line_ends`), no legend |
| Training curve | `training_curve` | loss vs steps; `pp.k_axis`, "lower is better" cue |
| Line + band | `line_band` | mean ± std/SEM over seeds: `pp.line_with_band`; say which band and n |
| Step plot | `step_plot` | piecewise-constant values (LR schedule, frontier): `where="post"` |
| Area chart | `area_chart` | one quantity whose magnitude is the point; start at 0 |
| Stacked area | `stacked_area` | shares over time (data mix); label bands at the right edge |
| Sparkline | `sparkline_row` | tiny trend per row; mark the last value. In LaTeX tables: `pp.sparkline` (see §16) |
| Two y-axes | `twin_axis` | only when two units share one x and the reader needs both; colour each axis like its line. Prefer two panels |

## 4. Scale and log — `s04_scaling.py`
| Chart | Recipe | When / rule |
|---|---|---|
| Log-log | `loglog` | power laws; when the range is under a decade, set plain ticks (`_plain_log_y`) |
| Semi-log | `semilog` | x spans decades (tokens, steps), y linear; mark chance level |
| Power-law fit | `power_law` | points + dashed fit + fitted equation on the plot: `pp.power_law_fit` |
| IsoFLOP curves | `isoflop` | loss vs size per compute budget; sequential colours light→dark = small→large; join the minima |
| Extrapolation | `extrapolation` | fit on small runs, predict big: solid where fitted, dashed + shaded beyond, the held-out big run as a star |

## 5. Two variables — `s05_scatter.py`
| Chart | Recipe | When / rule |
|---|---|---|
| Scatter | `scatter` | relation between two measures; small, slightly transparent markers |
| y = x scatter | `identity` | predicted vs true, calibration; `pp.identity_scatter`, equal axes, error metric on plot |
| Regression | `regression` | trend with uncertainty: fitted line + bootstrap band, r and n on the plot |
| Bubble | `bubble` | third variable as **area**; size legend required |
| Pareto / trade-off | `pareto` | accuracy vs cost; baselines' frontier as a dashed step (`pp.pareto_front`), ours as a connected family above it, say which way is better |
| Labelled scatter | `labelled_scatter` | few named points: names beside dots, hand-tuned offsets |
| Hexbin | `hexbin` | > 5k points; log counts with a colour bar |
| 2D density contour | `density_contour` | compare two point clouds without overplotting; 3–4 levels |
| Pair plot | `pair_plot` | 3–5 variables: scatter below, r above, histogram on the diagonal |
| Bland-Altman | `bland_altman` | agreement of two methods: difference vs mean, mean and ±1.96 SD lines labelled |

## 6. Grids and matrices — `s06_matrices.py`
| Chart | Recipe | When / rule |
|---|---|---|
| Heatmap | `heatmap` | values on a 2D grid; sequential map, values in cells (`pp.annotated_heatmap`) |
| Confusion matrix | `confusion` | normalise rows (say so in the colour-bar label) |
| Attention map | `attention_map` | token × token; greys, masked cells blank (NaN), not zero |
| Correlation matrix | `correlation` | diverging map fixed to [−1, 1], lower triangle only |
| Ablation heatmap | `ablation_heatmap` | all deltas one sign → sequential map; separate the average column |
| Hyperparameter grid | `hparam_grid` | box + bold the best cell |
| Clustered heatmap | `clustered_heatmap` | needs scipy; rows reordered by the dendrogram, z-scores on a diverging map |
| Similarity (CKA) | `similarity` | layer × layer; perceptual map (magma), origin lower |

## 7. Embeddings and high dimensions — `s07_embeddings.py`
| Chart | Recipe | When / rule |
|---|---|---|
| t-SNE | `tsne` | clusters; label them in place, no axis ticks (distances are not meaningful) |
| UMAP | `umap` | same rules as t-SNE; state n_neighbors / min_dist in the caption |
| PCA | `pca` | explained variance in the axis labels |
| Loss landscape 2D | `loss_landscape` | filled contours + thin white isolines, optimum starred |
| Loss landscape 3D | `loss_surface_3d` | only for a teaser; keep the 2D version for reading values |
| Parallel coordinates | `parallel_coords` | hyperparameter sweeps: highlight top runs, grey the rest; axes span the search space with round end labels ($10^{-5}$, 2k), log2 for batch size |
| Radar | `radar` | ≤ 6 axes, ≤ 3 models; prefer grouped bars or a dot plot when values must be compared |

## 8. Model evaluation — `s08_evaluation.py`
| Chart | Recipe | When / rule |
|---|---|---|
| ROC | `roc` | `pp.roc_curve`; AUC in the legend, chance diagonal |
| Precision-recall | `pr` | rare positives: `pp.pr_curve`; chance = positive rate line |
| Reliability diagram | `reliability` | `pp.reliability_diagram` returns ECE and prints it |
| Learning curve | `learning_curve` | score vs data size on log x, bands over seeds |
| Robustness curve | `robustness` | score vs corruption/shift; different markers per method |
| Win rate / Elo | `win_rate_elo` | `pp.dot_ci` sorted, CI whiskers |
| Pairwise win matrix | `pairwise_win` | diverging at 50 %, diagonal blank |
| Performance profile | `performance_profile` | `pp.performance_profile`; log τ, failures never count |
| Critical difference | `critical_difference` | `pp.critical_difference` (Nemenyi); bars join methods not significantly different |
| Pass@k | `pass_at_k` | `pp.pass_at_k` (unbiased, Chen et al. 2021); log₂ k; state n |
| Test-time compute | `test_time_compute` | accuracy vs thinking tokens, log x |

## 9. Interpretability — `s09_interpretability.py`
| Chart | Recipe | When / rule |
|---|---|---|
| Saliency map | `saliency` | input / map / overlay; overlay on a greyscale copy so colour = attribution only |
| Grad-CAM | `grad_cam` | one panel per class, class and probability in the title |
| Token highlight | `token_highlight` | diverging map centred at 0 with a colour bar |
| Feature visualization | `feature_viz` | grid of unit images, unit id under each |
| Probing vs layer | `probing` | bands over seeds + majority-class baseline |
| Logit lens | `logit_lens` | layer × position, top token written in each cell, colour = its probability |
| Activation patching | `activation_patching` | layer × position, diverging at 0 |

## 10. Qualitative figures — `s10_qualitative.py` (placeholder images from `recipes/_data.py`)
| Chart | Recipe | When / rule |
|---|---|---|
| Image grid | `image_grid` | samples; no gaps, no ticks; same crop size |
| Side-by-side | `side_by_side` | columns = methods, rows = examples; frame our column |
| Zoom-in inset | `zoom_inset_image` | `pp.zoom_inset` with the source box drawn |
| Failure cases | `failure_cases` | prediction vs truth in each title |
| Video frame strip | `video_strip` | time stamp per frame |
| Prompt + output | `prompt_box` | real model output verbatim; mark right/wrong |
| Segmentation / detection | `seg_det_overlay` | translucent masks, white contours, labelled boxes |
| Point cloud | `point_cloud` | colour by depth/height, axes off, rasterized points |
| Depth / flow | `depth_flow` | perceptual map with a colour bar in units; flow as arrows on greyscale |

## 11. Sets and time — `s11_sets_time.py`
| Chart | Recipe | When / rule |
|---|---|---|
| Timeline | `timeline` | stems alternate up/down so labels never collide |
| Venn | `venn` | 2–3 sets only, counts in each region |
| UpSet | `upset` | > 3 sets: intersection bars + membership dots + set sizes |

## 12. Flows and hierarchies — `s12_flows.py`
| Chart | Recipe | When / rule |
|---|---|---|
| Sankey | `sankey` | data filtering / routing; ribbons coloured by source, value on each node |
| Alluvial | `alluvial` | category changes across steps (same `_flow_plot` helper) |
| Network | `network` | node size = degree, colour = community; use networkx layouts for real graphs |
| Dendrogram | `dendrogram` | needs scipy; label leaves, x = distance |
| Treemap | `treemap` | dataset makeup; `pp.squarify`; list unlabelled small boxes |
| Sunburst | `sunburst` | two-level parts; inner = group, outer = members in tints |
| Chord | `chord` | symmetric flows among ≤ 6 groups |

## 13. Parts of a whole — `s13_parts.py`
| Chart | Recipe | When / rule |
|---|---|---|
| Donut | `donut` | ≤ 4 parts; labels outside with leader lines, n in the hole |
| Waffle | `waffle` | percentages people can count (1 square = 1 %) |
| Stacked 100 % bar | `stacked_100` | shares across groups; % labels in segments |
| Marimekko | `marimekko` | width and height both carry a share; label both |

## 14. Field-specific — `s14_science.py`
| Chart | Recipe | When / rule |
|---|---|---|
| Forest plot | `forest` | log axis for ratios, square size = weight, pooled diamond, line at no effect, estimate [95 % CI] printed per row |
| Kaplan–Meier | `kaplan_meier` | `pp.kaplan_meier`; step + CI band + censoring ticks, n per arm |
| Volcano | `volcano` | thresholds dashed, up red / down blue, label only top hits |
| Manhattan | `manhattan` | alternate two tints by chromosome, genome-wide line at 5 × 10⁻⁸ |
| MA plot | `ma_plot` | log mean expression vs log₂ FC, zero line |
| Phase diagram | `phase_diagram` | regions named in place, white boundaries |
| Spectrogram | `spectrogram` | dB colour bar, rasterized |
| Polar | `polar` | angular histograms; north up, clockwise for compass data |
| Ternary | `ternary` | three parts summing to 1, corners labelled, light grid, tick labels on each edge |
| Contour | `contour` | labelled isolines, log-spaced levels for wide ranges |
| Quiver | `quiver` | unit arrows coloured by magnitude (length alone is hard to read) |
| Choropleth | `choropleth` | tile grid (equal squares) needs no shapefile; quantile classes, sequential map, legend shows class edges; real boundaries: geopandas `gdf.plot(column=…, scheme="quantiles")` with the same classes |
| Ratio panel (HEP) | `ratio_panel` | `pp.ratio_axes`: stacked predictions + data with √N errors, ratio strip with uncertainty band and line at 1 |

## 15. Layouts — `s15_layouts.py`
| Chart | Recipe | When / rule |
|---|---|---|
| Small multiples | `small_multiples` | same plot per setting, `sharey=True`, labels once |
| Multi-panel (a, b, c) | `multi_panel` | one claim, several views; `pp.panel_letter` |
| Inset plot | `inset_plot` | zoom on a detail with `pp.zoom_inset` |
| Broken axis | `broken_axis` | `pp.broken_axis`; lines and points only, never bars |
| Marginal plots | `marginal` | `pp.marginal_axes`: scatter + edge histograms |
| Facet grid | `facet_grid` | rows × columns of conditions, row/column labels on the outer edge only |

## 16. Tables — `s16_tables.py` (return LaTeX; preamble: `booktabs, amssymb, graphicx, [table]xcolor`)
| Table | Recipe | When / rule |
|---|---|---|
| Booktabs results | `booktabs` | `pp.booktabs_table`: best bold, second underlined, ↑/↓ per column, ours shaded |
| Mean ± std | `mean_std` | `std=`: small grey ± after each value; say n seeds in the caption |
| Heat-coloured | `heat_table` | `cell_cmap="Blues"`: shade by rank within each column (light half only, text stays readable) |
| Sparklines / mini bars | `sparkline_table` | `pp.sparkline` writes a tiny PDF per row; mini bars are `\rule` |
| Ablation | `ablation` | `pp.ablation_table`: a ✓ column per component, then scores |

# Showing uncertainty

Reviewers at top venues increasingly ask "over how many seeds?" A figure
that answers before they ask is more convincing.

## Pick the right interval
| You want to show | Use | Note |
|---|---|---|
| Run-to-run spread (how much a single run varies) | ± std | `line_with_band(band="std")` |
| Precision of the mean (is A really above B?) | 95 % CI ≈ mean ± 1.96·SEM, or bootstrap | `band="sem"` shows ±1 SEM, not a CI |
| Few runs (n ≤ 5) | all runs as thin lines or points, plus the mean | intervals from 3 seeds are not meaningful |
| Skewed metrics (latency, reward) | median with IQR or percentile bootstrap | means hide tails |
| Benchmark accuracy on N items | binomial / bootstrap CI over items | small test sets have wide CIs |

Bootstrap CI over items (no extra dependency):

```python
def bootstrap_ci(x, n=10_000, alpha=0.05, rng=np.random.default_rng(0)):
    x = np.asarray(x); idx = rng.integers(0, len(x), (n, len(x)))
    m = x[idx].mean(1)
    return np.quantile(m, [alpha / 2, 1 - alpha / 2])
```

## Draw it
- Curves: shaded band (`alpha` 0.15–0.25, no edge) under a solid mean line.
- Bars: thin error bars (`capsize=2`, `lw=0.8`) in a dark neutral, not in
  the bar colour.
- Dot plots with horizontal CI whiskers beat bars when the baseline is not zero.
- Show the raw points (jittered strip) over box/violin when n is small.

## Say it in the caption
"Mean over 5 seeds; shaded region is ±1 std." / "Error bars: 95 %
bootstrap CI over the 1,319 test problems." Never leave a band unexplained.

## Do not
- Do not smooth curves without saying so (state the EMA factor or window).
- Do not plot the best seed as if it were typical.
- Do not use overlapping/non-overlapping error bars as a significance test;
  report the test.

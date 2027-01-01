# Pooling before optimization in a binary IV model

This benchmark compares three ways to evaluate the same fitted multinomial
logit. Row-wise adjustment averages the conditional bounds. Two groups
average the predicted arm tables separately below and above X = 0 before
applying the bounds. Full pooling averages each arm table over all X first.
All three use the empirical distribution of X, including when standardizing
a particular instrument arm.

For this affine dual, averaging before taking a maximum can only decrease
the lower endpoint. Averaging before taking a minimum can only increase
the upper endpoint. The benchmark checks nesting on every paired draw.
A wider estimate can help when noisy maximization pushes the endpoints
inward. It can also discard real variation in which formula is optimal.

## Design

X is uniform on [-1, 1]. Z is an independent fair coin. Treatment matches
Z with probability expit(slope × (X − shift)). The outcome risks under
D = 0 and D = 1 are 0.4 and 0.6, independently of assignment given D.
The fitted joint multinomial logit is correctly specified. The IV bounds
allow unobserved confounding and impose no treatment monotonicity.

The tie, mild and strong designs use (slope, shift) of (0, 0), (0.25, 0)
and (2, 0.3). If q is the larger of the match and mismatch probabilities,
the conditional bounds are [1.2q − 1, 1 − 0.8q]. The benchmark checks
this formula against a 16-response-type primal LP and the AutoBounds dual,
then integrates over X to obtain the population target.

Run from the repository root with the inference and symbolic extras installed.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m examples.gcomp_pooling --output reports/gcomp-pooling.csv
```

The [results](../reports/gcomp-pooling.csv) use seed 420 and 500 draws
per setting. MAE averages the absolute errors of the two endpoints against
the fully adjusted population bounds. The Monte Carlo standard error refers
to the paired difference in MAE versus row-wise adjustment. Width, errors
and median times use draws where all three methods succeeded. Compatibility
failures count only successful fits. Timings include fit and prediction
plus envelope evaluation, excluding one-time symbolic setup and data
generation. These are point estimates. The experiment does not measure
confidence interval coverage.

## Results

Mean absolute endpoint error on the paired samples follows.

| Design | n | Paired draws | Pooled | Two groups | Row-wise |
|---|---:|---:|---:|---:|---:|
| Tie | 50 | 375 | .1069 | .1324 | .1413 |
| Mild | 50 | 399 | .0935 | .1149 | .1234 |
| Strong | 50 | 410 | .1258 | .0966 | .1023 |
| Tie | 100 | 482 | .0787 | .0969 | .1024 |
| Mild | 100 | 489 | .0622 | .0757 | .0804 |
| Strong | 100 | 496 | .1158 | .0654 | .0690 |
| Strong | 1000 | 500 | .1135 | .0300 | .0233 |

At n = 100 in the tie design, the true width was 1. Row-wise evaluation
averaged 0.802 versus 0.861 after pooling. In the strong design, the best
dual branch changes at X = 0.3. Pooling lost information even at n = 1000.
The two-group split at zero also missed the exact switch point.

At n = 50, 50 of 1,500 fits failed. Of the remaining 1,450 fits, 266 failed
row-wise compatibility checks and all 1,450 passed after pooling. A pooled
check cannot certify compatibility of each conditional distribution.

Symbolic setup took 1.18 seconds once. At n = 100 the median fit plus
evaluation took 4.4–5.2 ms across designs and methods. At n = 1000 pooling
saved about 0.3 ms. These timings apply to the reusable symbolic IV formula.

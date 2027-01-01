# Coverage of regression-adjusted bounds

The default g-computation interval is a pointwise approximation. Even with
a correctly specified multinomial logit, sparse data can prevent estimation
and small samples can give less than nominal coverage.

## Results

Each row uses 500 independent samples. Coverage is the percentage of
**returned** nominal 95% intervals containing the entire population
identified set. MCSE is the estimated Monte Carlo standard error in
percentage points among successful fits. Width is the average length of
the returned interval.

| Design | n | Failed fits | Covered / returned | Coverage | MCSE | Width |
|---|---:|---:|---:|---:|---:|---:|
| Regular | 100 | 2 | 473 / 498 | 95.0% | 1.0 | .384 |
| Regular | 500 | 0 | 464 / 500 | 92.8% | 1.2 | .172 |
| Sparse | 100 | 388 | 104 / 112 | 92.9% | 2.4 | .366 |
| Sparse | 500 | 10 | 456 / 490 | 93.1% | 1.1 | .164 |
| Weak overlap | 100 | 387 | 112 / 113 | 99.1% | 0.9 | .775 |
| Weak overlap | 500 | 7 | 462 / 493 | 93.7% | 1.1 | .388 |
| Exact tie | 100 | 0 | 458 / 500 | 91.6% | 1.2 | .757 |
| Exact tie | 500 | 0 | 468 / 500 | 93.6% | 1.1 | .618 |
| Near tie | 100 | 0 | 468 / 500 | 93.6% | 1.1 | .754 |
| Near tie | 500 | 0 | 485 / 500 | 97.0% | 0.8 | .617 |

With weak overlap at n = 100, only 112 of 500 attempts produced an interval
covering the target. The high conditional coverage therefore gives little
reassurance about performance on a new sample. The unpenalized logit can
fail when response categories are absent or separated. The simulation
counts each failed fit once and never draws a replacement sample.

## Design

All observations are independent. A binary baseline X has prevalence
one half except in the sparse design, where it has prevalence 5%.
Treatment is independent of potential outcomes given X. Its probabilities
at X = 0 and X = 1 are .4 and .6, or .05 and .95 for weak overlap.
With one binary predictor the joint logit is saturated. This example
offers no smoothing across X levels through a shared trend.

* For the ATE, the risks under control and treatment are (.2, .6) at
  X = 0 and (.4, .5) at X = 1. The population ATE is .25, or .385 with
  the rare group. Automatic inference selected the ordinary delta method.
* For the probability of benefit, both risks equal .5 in the exact tie
  design. In the near tie design the control risk remains .5 and the
  treatment risk is .52 or .48. Given risks p0 and p1, the conditional
  bounds are max(0, p1 − p0) and min(p1, 1 − p0). Averaging gives
  [0, .5] and [.01, .49], respectively. Automatic inference selected
  directional delta with 2,000 shared Gaussian draws.

The simulation refits the model and re-estimates population shares on each
sample. Only the symbolic formula is cached. The script checks the first
successful fit per setting against the public solve method. The study
does not assess custom estimators, refitted subsampling, continuous
covariates, model misspecification or experimental pooling.

## Reproduction

Install the inference and symbolic extras and run from the repository root.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m examples.gcomp_coverage --output reports/gcomp-coverage.csv
python -m examples.gcomp_coverage --followup --reps 2000 --seed 421 --output reports/gcomp-coverage-followup.csv
```

The [main run](../reports/gcomp-coverage.csv) uses seed 420.
After reviewing the main results, we repeated two settings with
[2,000 fresh samples each](../reports/gcomp-coverage-followup.csv).
Every fit succeeded. In the regular design at n = 500, 1,900 intervals
covered the ATE (95.0%, MCSE 0.49 percentage points). At the exact tie
with n = 100, only 1,848 covered both endpoints (92.4%, MCSE 0.59
percentage points). Undercoverage persisted in this small-sample tie
design. These follow-ups were selected after seeing the initial results
and do not establish coverage for other settings.

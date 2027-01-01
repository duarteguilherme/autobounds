# Coverage of fixed-grid continuous ATE bounds

The main question is whether the interval covers **both population endpoints**
of the binned model at the same time. A procedure can cover a true ATE deep
inside the bounds while missing an endpoint. The distinction matters here.
The true ATE was covered in every replication.

## Results

Each design used 1,000 independent samples of 500 observations and 1,000
draws per interval. Coverage is for a nominal 95% interval. Width is measured
in outcome units on a scale from 0 to 1. Times are seconds for one public
`solve` call on the first sample, including symbolic search or numerical
refits. The two entries in each column give **Fang–Santos / corrected
subsampling**, respectively.

| Design | Bins | Both endpoints covered | Mean width | Seconds |
|---|---:|---:|---:|---:|
| Randomized | 2 | 94.2% / 94.2% | 1.086 / 1.086 | 0.70 / 21.48 |
| Randomized | 4 | 94.9% / 94.4% | 0.596 / 0.596 | 0.77 / 27.11 |
| Randomized | 8 | 96.3% / 95.9% | 0.348 / 0.348 | 2.37 / 46.87 |
| Confounding allowed | 2 | 94.9% / 93.8% | 1.543 / 1.543 | 0.89 / 21.25 |
| Confounding allowed | 4 | 95.0% / 94.8% | 1.298 / 1.297 | 0.72 / 23.73 |
| Confounding allowed | 8 | 95.4% / 95.6% | 1.174 / 1.174 | 4.30 / 46.66 |
| Null instrument | 2 | 94.4% / — | 1.559 / — | 1.00 / — |

Monte Carlo standard errors for coverage are about 0.6–0.8 percentage points.
Small differences here give little reason to favor either method on coverage.
Timing is machine-dependent and based on single calls. The comparison
supports trying the symbolic method first in these examples. Finer grids
reduce coarsening error but increase cost and can create sparse cells.
The study does not identify a universally best number of bins.

For the null instrument, symbolic searches with three and four bins exceeded
the study's 20-second budget. Only two bins are included in the coverage
table. To bypass a long symbolic search use `symbolic_timeout=0`. The
ordinary automatic search budget is 300 seconds. A timeout gives no
information about whether the model is feasible.

## Designs and checks

* In the randomized design, treatment is a fair coin. The density on
  [0, 1] is `1 + 0.4 (2y − 1)` under treatment and `1 − 0.4 (2y − 1)`
  under control. The continuous ATE is 0.4/3. The two bounds use the
  respective conditional means of the opposite bin edges.
* The confounded model allows a common cause of treatment and outcome.
  It uses the same data and true effect, so the difference comes from
  allowing confounding in the analysis. Missing potential outcomes may
  range over the full support. For instance, the lower bound uses the lower
  treated edges for treated units, zero for their missing counterparts
  in the control group, the upper control edges for control units and one
  for the missing control outcomes in the treated group.
* In the instrumental-variable design, instrument and treatment are
  independent fair coins and the outcome is independent uniform. The ATE
  is zero. The two instrument arms have identical population tables, so
  several constraints tie. Always-takers and never-takers attain the
  consistency bounds, with endpoints `±(0.5 + 0.5 / bins)`.

The simulation integrates the densities over equal bins, samples exact
multinomial counts and reuses the symbolic formulas within each design.
For the first two designs it checks both estimates against closed forms
on every sample. For subsampling it draws 77 rows without replacement by
sampling multivariate hypergeometric counts and evaluates those same
closed forms. The correction multiplies the centered deviations by
`sqrt(77 / (500 − 77))`. These shortcuts keep the simulation practical.
The CSV separates median calibration time with shortcuts from public
API time. All samples had full cell support. The script skips incomplete
tables and reports the number retained in `eligible`.

These examples do not evaluate adaptive grids, rare cells, adjusted
models, or general nonlinear constraints. They provide no uniform
coverage guarantee.

## Reproduce

Run with the symbolic and numerical solver dependencies installed from the
repository root.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m examples.continuous_coverage --output reports/continuous-coverage.csv
```

See the [simulation code](../examples/continuous_coverage.py),
[results](../reports/continuous-coverage.csv) and
[fixed-grid inference guide](continuous-outcomes.md).

# Cost of pooling and factorial projection

These timings accompany the [coverage experiments](kl-distinct-arms.md).
The target for distinct arms is the success probability under intervention
on the first factor alone. Both methods use the same sparse elimination of
the response table. Clopper–Pearson (CP) uses simultaneous binomial limits
and a linear program. KL uses one Wilks cutoff for the observational table
and all arms combined, with exponential cones.

## Wall time for both endpoints

[Paired observations](../reports/kl-paired-time.csv) include matrix construction,
solver setup, optimization and retries from counts. Each entry is median
(p95) in milliseconds. The two methods alternated order on identical draws
in a serial run with one Clarabel thread. For each of 13 designs we selected
draws 0, 25, 50 and 75 in each of the ten original batches. There were 100
experimental observations per arm and the same total observational sample size.

| Arms | Pairs | CP | KL |
|---:|---:|---:|---:|
| 4 | 120 | 4.46 (5.83) | 3.16 (4.13) |
| 16 | 120 | 6.36 (7.83) | 5.82 (7.08) |
| 64 | 120 | 12.87 (16.55) | 18.59 (25.13) |
| 256 | 160 | 42.07 (50.02) | 60.88 (79.05) |

At four arms CP spent a median 4.07 ms building constraints and 0.19 ms
optimizing. KL spent 2.42 and 0.55 ms respectively. At 256 arms optimization
alone took 23.43 ms for CP and 45.55 ms for KL. Component medians exclude
solver setup and need not sum to median wall time.

One paired KL run needed a retry. Three KL runs returned AlmostSolved on
one side. All other final statuses were Solved. The sum of absolute endpoint
primal–dual gaps was below 0.000001 per interval. Separately, all 39
[previously unresolved KL draws](../reports/kl-retry-time.csv) solved after
multiplying the objective of the affected endpoint by ten and dividing its
reported values by ten. At 256 arms these selected cases took a median
97.16 ms including 32.29 ms for the retry. Each solve attempt had a 10 s
limit.

## Pooling and the public interface

For a prespecified common risk, [pooled timings](../reports/kl-pooled-time.csv)
include adding counts and computing two scalar endpoints. With 64 studies of
100 observations each, median times over 1,000 datasets were 10.4 microseconds
for CP and 85.1 microseconds for KL. The KL implementation uses numerical
root finding with a precomputed cutoff.

The [public CP check](../reports/kl-api-time.csv) used three regular draws
each at four and eight arms. Median solve calls took 539 and 568 ms,
respectively, versus 5.47 and 5.80 ms for reduced CP on those same draws.
Maximum absolute endpoint disagreement was below 1.2e-8. The public call
uses the general SCIP workflow with raw data supplied before timing the solve.
The prototype starts from counts and uses Clarabel. This comparison cannot
isolate the effect of elimination, backend or startup costs. The sparse
formulation depends on the particular graph and target. General nonlinear
models require [separate benchmarks](kl-stress.md).

## Reproduction

From the repository root with SciPy, Clarabel (tested with 0.11.1) and the
AutoBounds solver dependencies installed, retain the original
[retry input](../reports/kl-distinct-misses.csv) and run

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m examples.kl_paired_timing
python -m examples.kl_api_timing
python -m pytest tests/test_kl_*.py -q
```

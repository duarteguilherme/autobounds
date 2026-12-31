# Asymptotic KL under sparse sampling and difficult optimization

These experiments use the joint likelihood region with S equal to the sum of
sample size times empirical-to-model KL divergence across independent tables.
The threshold is half the 95th percentile of chi-square with nominal degrees
of freedom equal to the sum of cell counts minus one per table. Here cell
counts means the number of possible categories, including unobserved ones.
The comparison uses conditional Clopper–Pearson (CP) with Bonferroni allocation.
The research scripts leave the production API unchanged.

## When nominal 95% fails

**One intervention.** With n=500 and risk 0.004, [exact enumeration](../reports/kl-single.csv)
gives 84.89% coverage for Wilks and 98.37% for CP. There are two expected
events. At zero observed events, S at the truth is −500 log(0.996) = 2.004,
above the cutoff 1.921. That outcome alone has probability 13.48%. For a risk
just above 1−exp(−1.921/500), the zero count falls just outside the region.
Using the unrounded cutoff gives an example with 83.99% coverage. This is a
two-category multinomial and a causal risk in a single randomized arm.

**Two-arm risk difference.** The result depends on the target. For control
risk zero and equal sample sizes per arm, the [treated risk scan](../reports/kl-two-arm.csv)
found minimum coverage from 94.57% to 94.78% at n = 10, 50, 500 and 2,000
per arm. Each point uses exact binomial probabilities with the nuisance risk
profiled as in the [calibration study](kl-calibration.md). The scan covers
500 log-spaced risks from 0.000001 to 0.5 plus the zero-count threshold.
This is a grid search over one slice of the parameter space.

**Repeated experimental samples.** Suppose m independent studies measure the
same interventional risk p, each with n observations. Construct a product
region with m binomial terms and m degrees of freedom, then impose the common
risk. This models the cost of keeping redundant reports separate. For m
genuinely different interventions with different risks the following results
need not hold.

| Studies | Wilks coverage | Empty intersection | CP coverage | Wilks after pooling |
|---:|---:|---:|---:|---:|
| 4 | 95.69% | 1.58% | 99.23% | 94.90% |
| 16 | 92.16% | 5.46% | 99.41% | 95.23% |
| 64 | 81.15% | 16.50% | 97.69% | 94.77% |
| 256 | 45.08% | 53.10% | 98.66% | 94.96% |
| 1,024 | 1.49% | 98.43% | 99.26% | 95.02% |

[Simulation results](../reports/kl-repeated.csv) use n=100 per study, p=0.013,
50,000 trials per cell, and count empty regions as misses. Monte Carlo
standard error is at most 0.224 percentage points. Compute S at p to check
coverage directly. Its minimum over p is S at the pooled estimate. If this
minimum exceeds the threshold, no compatible law exists inside the region
even though the assumed sampling model generated the data. Pooling here is
justified by the predeclared identical sampling law. It drops the between-study
compatibility check. At p=0.5 unpooled coverage was 94.73% with 64 studies.

There is also a simple exact failure. With n=2, p=0.5 each study contributes
either zero or 2 log 2 with equal probability. Therefore coverage is the
Binomial(m, 0.5) CDF evaluated at floor(cutoff/(2 log 2)). At m=64 this is
35.40%. It tends to zero because the average score converges to log 2 whereas
the cutoff divided by m tends to 0.5. The growing number of small studies is
outside ordinary fixed-dimensional Wilks asymptotics.

## Nonlinear optimization

[SCIP results](../reports/kl-nonlinear-stress.csv) use n=1,000, five shared
seeds with 0.5 seconds per endpoint, and one repeated seed with 5 seconds per
endpoint. Separate cases ran concurrently. Both methods start with the same
graph and target. CP adds rectangular rows. KL factors the joint probabilities
over response blocks and sums log block masses after verifying each cell has
Cartesian support. Both use compiled AutoBounds response programs and
sequential SCIP endpoints in-process. The degree column in the CSV refers
to the polynomial portion before adding logarithms. Raw dual bounds can exceed
the known target range. Intersect with that range when interpreting results.

| Case | Mean CP time (s) | Mean KL time (s) | Mean CP gap | Mean KL gap |
|---|---:|---:|---:|---:|
| Benefit | 0.60 | 0.95 | 0.00001 | 0.008 |
| Front-door | 1.02 | 1.01 | 0.00052 | 0.011 |
| Napkin | 1.03 | 1.01 | 0.042 | 0.383 |
| Two parallel mediators | 0.53 | 0.52 | 0.040 | 0.283 |
| Three parallel mediators | 0.98 | 1.16 | 0.761 | 2.718 |
| Five-level mediator | 0.055 | 1.065 | 0 | 0.329 |

The gap is the raw outer width minus the distance between feasible endpoint
witnesses. The times include model construction. Under this short cap, KL
finished both endpoints in zero of 30 fits, CP in six. All returned finite
duals and primal witnesses. The largest recomputed excess over the KL limit
was under 0.000001. The five-level case is affine before adding logs and could
use a dedicated convex solver. The table measures the cost of using one SCIP
backend across these cases. The other cases are nonlinear. The three-mediator
target is the probability of benefit through three binary mediators and a
noisy parity outcome, with a degree-four objective relation.

[Extended runs](../reports/kl-extended.csv) used 30 seconds per endpoint
on seed 9000. On napkin both methods hit both limits. KL gave [0.049, 0.424]
with 0.0052 combined gap, CP [−0.081, 0.489] with 0.000094 gap. On the
three-mediator case, KL used 60.2 seconds for [0.012, 0.896] with 0.419
gap. CP used 30.5 seconds for [0.012, 0.582] with 0.023 gap. At five seconds
per endpoint KL had given no improvement over the trivial [0,1] range for
that probability. A wide unfinished interval alone cannot establish that
the underlying statistical region is wider.

## Factorial fusion

The [sparse benchmark](../reports/kl-factorial-sparse.csv) combines one
observational sample with 100 observations per experimental arm. There are
also 100 observational rows per arm on average. The population has uniform
natural assignment and risks 0.2 and 0.7 depending on the first factor.
The solver permits arbitrary confounding. Use the target P(Y(1,B)=1) with B
the vector of remaining factors. These are specialized Clarabel programs,
with three seeds per size, both endpoints and matrix construction timed.

Let o(a,b,y) be natural cell probabilities, h(a,b) experimental success
risks, and r(b) the success mass under (1,b) among people with natural B=b.
The target is the sum of r(b). Exact feasibility requires nonnegative
normalized o, and for each b,

    o(0,b,1) ≤ h(0,b) ≤ 1−o(0,b,0)
    o(1,b,1) ≤ r(b) ≤ P(B=b)−o(1,b,0)
    r(b) ≤ h(1,b) ≤ r(b)+1−P(B=b).

These inequalities are sufficient because each outcome can be assigned its
remaining success mass within each allowed group, independently conditional
on the natural cells. No extra restrictions on joint potential outcomes are
imposed. Both primal and dual endpoints match the full 64-type construction
for the two-factor test. Replacing repeated sums of all observational masses
with one constant variable fixed to one prevents dense matrix rows. See also
the [dense formulation timings](../reports/kl-factorial-scale.csv).

Median seconds over three samples including both endpoints follow. All
sparse calls returned solved status.

| Arms | CP | KL |
|---:|---:|---:|
| 32 | 0.008 | 0.010 |
| 128 | 0.019 | 0.031 |
| 512 | 0.071 | 0.139 |
| 1,024 | 0.156 | 0.261 |
| 4,096 | 0.832 | 1.216 |

At 512 arms the dense version took 22.19 seconds for CP and 6.73 seconds
for KL. Maximum absolute difference between sparse and dense endpoints
over the shared designs was below 0.00000006. The 4,096-arm example used
14,337 CP variables and 30,721 KL variables. These are timing checks only.
They do not establish coverage in high dimensions.

## Reproduction

Use SciPy, PySCIPOpt and Clarabel. The scripts require no production changes.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m examples.kl_coverage_stress
python -m examples.kl_stress
python -c 'from examples.kl_stress import extended; extended()'
python -m examples.kl_factorial_scale
python -m examples.kl_factorial_scale --dense
python -m pytest tests/test_kl_stress.py tests/test_kl_calibration.py tests/test_kl_projection_comparison.py
```

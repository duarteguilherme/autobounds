# Adjustment for discrete baseline covariates

Supply one raw sample and list the baseline columns in `covariates`.
The DAG describes the causal model **within** each observed covariate
combination. The baseline variables can cause every modeled variable and
have no causes in the model. Leave those baseline columns outside the DAG.
All other assumptions must hold separately in each stratum.

For an additive target such as an ATE, write the conditional bounds as
$[L_x,U_x]$. If any combination of feasible stratum models is allowed,
the empirical population bounds are
$[\sum_x n_x L_x/n,\sum_x n_x U_x/n]$. The lower and upper endpoint
models can each be chosen independently across groups. A missing treatment
arm can widen the conditional bounds. The group retains its full weight.

Only observed combinations contribute to the empirical point estimate.
Missing covariate values form their own groups. This does not correct for
informative missingness. Use
`return_dgps=True` in a point solve to inspect stratum weights and models
in `result["dgps"]["lower"]["strata"]` and the corresponding upper list.

## Automatic selection

With external covariates, `adjustment="auto"` is the default. Selection
runs once at data entry and stays fixed during resampling. To reproduce
the previous behavior, use `adjustment="empirical"`. Specify
`adjustment="gcomp"` to require [regression adjustment](gcomp.md).

For one complete observational table, let G count distinct baseline
combinations and C count all possible joint cells of the observed DAG
variables. AutoBounds uses observed group frequencies when G is below 10
or n is at least 2 × G × C. Otherwise it considers an additive joint
multinomial logit. It keeps observed frequencies for missing values, missing
response classes, constant predictors, unused categories, a design with
at least G columns including the intercept, or at least n regression
coefficients. Automatic regression requires the inference extra. Numeric
codes enter linearly. Cast categorical codes to categorical dtype first.

These cutoffs are heuristics. They do not establish overlap, detect all
rank deficiencies or ensure a correctly specified regression. Automatic
regression emits a warning. A failed fit raises an error without changing
estimators. The intervals do not account for estimator selection. Prespecify
the method and target for confirmatory analyses. Use empirical adjustment
explicitly for projection, cross-fitting or exporting stratum models.

```python
from autobounds import DAG, causalProblem

problem = causalProblem(DAG("D -> Y"))
problem.read_data(data, covariates=["age_group", "region"], adjustment="empirical")
problem.set_ate("D", "Y")
result = problem.solve(ci=True, seed=42)
print(result["adjustment"], result["adjustment_reason"], result["ci method"])
```

The rest of this guide describes the empirical estimator. Both estimators
average conditional bounds. The default target is fixed for empirical
adjustment and population for regression.

## Check for sparse groups

**Reliable subsampling inference with sparse strata is not solved in general.**
Discrete adjustment works in many settings. In our benchmarks, the point
bounds matched independent calculations even with 500 groups and missing
treatment arms. A solver can compute those bounds accurately while a nominal
95% interval still covers the population target much less often than 95%.

Check the joint covariate combinations and treatment arms. For binary
treatment `D`, the following table puts the smallest groups first.

```python
counts = (
    data.groupby(["age_group", "region", "D"], observed=True, dropna=False)
    .size().unstack("D", fill_value=0).reindex(columns=[0, 1], fill_value=0)
)
print(counts.assign(total=counts.sum(axis=1)).sort_values("total").head(10))
```

Look for groups with only one or two rows, arms with few or no observations,
and rare outcomes within arms. A zero count can reflect chance or a treatment
that is never assigned in that group. AutoBounds can leave the corresponding
response unrestricted by the data. Resampling cannot recover the missing
information. There is no universal minimum count that guarantees coverage.

For example, a group with 10 of 1,000 observations disappears from about
26% of whole-row draws of size 125. Fixed allocation keeps the group but
may give it just one row. In an [exact calculation](strata-weight-audit.md)
with a 1% group and all successes confined to that group, the nominal 95%
whole-row interval for the binary mean covered only 73.4% of the time when
the within-group success probability was one half.

Sparse groups also amplify [selection bias](#bias-from-optimizing-noisy-conditional-probabilities)
and can make empirical frequencies incompatible with the model. Inspect
the support diagnostics below and the counts of failed or relaxed draws.
Consider [simultaneous projection](#simultaneous-projection-for-sparse-groups)
for the same target. Its intervals can be wide when the data carry little
information. Merging groups can change the causal assumptions and requires
substantive justification.

The [hybrid approach](strata-weight-audit.md) that perturbs shares separately
improved some rare-group examples but still fell short of nominal coverage.
It remains experimental. Choosing draw sizes separately by group is another
open question.

## Choose the population for inference

The adjusted point estimate weights the observed groups by their sample
shares. The interval depends on whether those shares are part of the target.

```python
fixed = problem.solve(ci=True, covariate_target="fixed", seed=42)
population = problem.solve(ci=True, covariate_target="population", seed=42)
print(population["inference"]["support"])
```

- **Fixed** is the default. It targets the observed mix of baseline groups.
  Under subsampling, draws preserve every group and use the original weights, including after
  rounding. A group with only one observation has no within-group resampling
  variation. The global finite-population correction is approximate if
  sampling fractions differ across groups.
- **Population** targets the distribution generating independent sample rows.
  Subsampling draws whole rows without replacement and recomputes shares in
  every draw. A group absent from a draw has zero weight in that draw.
  This covers variation in the mix of groups. It cannot learn the outcome
  distribution of groups never observed in the original sample.

AutoBounds warns about singleton groups, allocations of one and small
expected draw counts. Check the support diagnostics before interpreting a
subsampling interval. Coverage may be poor with sparse cells, many strata
or ties. When every fixed group is sampled in full, AutoBounds rejects
subsampling because the draws cannot vary.

## Delta inference

For `ci=True` and `ci_method="auto"`, AutoBounds tries to derive one
affine formula for all groups, even on small datasets. The default search
budget is 300 seconds. Automatic delta inference requires compatible
tables and at least five observations in **every joint DAG cell within
every observed group**. Five is a screening heuristic. If the formula or
support check fails, automatic inference uses corrected subsampling and
reports the reason in `result["inference"]["symbolic_fallback"]`.
Consider simultaneous projection with sparse groups.

With smooth endpoints AutoBounds uses ordinary delta standard errors.
Near ties it uses Fang–Santos directional delta. For each group, AutoBounds
propagates the empirical multinomial covariance through the conditional
arm normalization and all competing affine expressions. It retains
expressions within `kappa` estimated contrast standard errors of the optimum,
defaulting to sqrt(log(n)). Each Gaussian draw uses the same cell shocks
for both endpoints within a group, takes the appropriate extreme separately
in every group and weights those results by group shares. Population
inference adds the multinomial variation of those shares. Under independent
sampling this term is uncorrelated with the within-group scores.

Use `ci_method="delta"` to require smooth endpoints or
`ci_method="directional_delta"` to force the directional calculation.
Both require positive cell counts. Explicit requests with counts below
five issue a warning. Set `nsamples` for the Gaussian draw count (default
10,000). Use `ci_method="recentered_subsampling"` or a subsampling control
such as `subsample_size` to select subsampling. The delta approximation
assumes independent observations, a fixed finite set of groups and stable
positive cell probabilities. It offers no uniform coverage guarantee.

### Coverage check

In the [binary designs](gcomp-coverage.md), we checked whether the nominal
95% empirical delta interval contains both population endpoints. The
denominator includes only draws passing the five-per-cell screen. These
figures do not evaluate subsampling on the other draws or the coverage
of the combined selection procedure.

| Design | n | Eligible / simulated | Covered / eligible | Coverage |
|---|---:|---:|---:|---:|
| Regular ATE | 100 | 587 / 1,000 | 566 / 587 | 96.4% |
| Regular ATE | 500 | 1,000 / 1,000 | 955 / 1,000 | 95.5% |
| Benefit, exact ties | 100 | 920 / 1,000 | 873 / 920 | 94.9% |
| Benefit, exact ties | 500 | 5,000 / 5,000 | 4,699 / 5,000 | 94.0% |

We extended the last setting from 1,000 to 5,000 draws after seeing
92.7% coverage in the first 1,000. Some undercoverage persisted. To
reproduce the [results](../reports/empirical-delta-coverage.csv), run
`python -m examples.empirical_delta_coverage` with the symbolic extra.
The simulation uses population shares, seed 421 and 2,000 Gaussian draws
for directional inference.

## Simultaneous projection for sparse groups

Use the inference extra for this method. It works even when every observed
group contains a single observation. It can be conservative.

```python
fixed = problem.solve(ci=True, ci_method="projection", alpha=0.05)
print(fixed["status"], fixed["outer"])

# Specify the possible combinations from the study design before sampling.
import pandas as pd
from itertools import product

support = pd.DataFrame(
    product(["younger", "older"], ["north", "south"]),
    columns=["age_group", "region"],
)
population = problem.solve(
    ci=True, ci_method="projection", covariate_target="population",
    covariate_support=support, alpha=0.05,
)
print(population["outer"], population["sources"])
```

With fixed weights, the procedure conditions on the covariates, divides
the error budget equally across populated groups and uses Bonferroni
Clopper–Pearson constraints for the probability splits inside each group.
It optimizes over those simultaneous regions while keeping the causal
assumptions. Each group has its own solver status in `sources`.

For population projection, supply every possible combination exactly once,
including groups with zero observations. Using only combinations discovered
in the sample can invalidate the guarantee. With multiple possible groups,
half the error budget covers all group shares using simultaneous binomial
intervals. The other half covers the conditional distributions. A group
with no data retains its full causal model. Each endpoint is optimized over
the allowed shares subject to their sum being one. One possible group
has weight one by design.

Under independent sampling, correct prespecified group models and support,
and valid numerical outer bounds, a union bound controls the probability
of excluding the population identified set by the requested alpha.
This argument uses neither differentiability nor unique active constraints.
Projection can return an empty region. Inspect the status before using it.
This workflow supports one discrete sample and Clopper–Pearson projection.

## Bias from optimizing noisy conditional probabilities

Maximizing noisy affine estimates can raise a lower endpoint in expectation.
Minimizing them can lower the upper endpoint. This inward bias may accumulate
when the sample is divided into many small groups.

```python
fit = problem.solve(crossfit=True, seed=42)
print(fit["point lb dual"], fit["point ub dual"])
print(fit["crossfit"])
```

For complete affine symbolic envelopes, this option splits rows into two
halves within each group. Each training half selects one lower and one
upper affine expression. Its opposite half evaluates those expressions.
Validation halves contribute in proportion to their row counts. When a
validation half lacks a conditional arm, the calculation uses the least
favorable coefficient over that arm's entire probability simplex. An empty
training table uses uniform probabilities only to choose a branch.

A selected lower expression at the population probabilities is at most the
true lower bound. The corresponding upper expression is at least the true
upper bound. Holding out the evaluation data avoids reusing the noise that
selected a branch. With unbiased validation probabilities this gives
outward bias in expectation or equality. Missing arms can make the result
wider. There is no general unbiased estimator here, and a single split
can give crossed endpoints. The separate `crossfit` result flags crossings.
The original point fields, compatibility diagnostics and CI calculation
remain separate. Use a point call without `ci=True` for this option.

## Incompatible samples and nonadditive targets

- Any unusable stratum invalidates the aggregate. Inspect `failed_strata`
  on a point solve. Full-sample subsampling checks keep the assumptions
  intact. Projection can remain informative when exact sample frequencies
  violate the model, because it allows sampling error.
- The default `failure_policy="iis"` attempts targeted assumption relaxation
  in infeasible draws. Use `failure_policy="conservative"` to forbid
  relaxation and count every failed draw against both confidence tails.
  Enough failures return the allowed endpoint limits, or unbounded tails
  for targets without limits. This handling alone does not prove coverage.
- AutoBounds rejects products of marginal probabilities, explicit ratios
  and conditional estimands in this workflow. A joint event entered via
  `p("D=1&Y=1")` is a single probability and can be averaged. A marginal
  ratio or a product of averages needs a joint calculation.
- Restrictions linking groups, multiple stratified sources and continuous
  covariate modeling are outside this workflow.

## How AutoBounds selects a solver

The default `problem.solve(strata_solver="auto")` uses two optimizations.
Both last for one call to `solve`. Changes to data or assumptions in a
later call therefore trigger a fresh calculation.

1. Each thread doing numerical solves reuses a pair of SCIP processes.
   Each job builds a fresh model. A cancelled worker is replaced on the
   next job. The monitor allows up to 50 ms within the time limit to
   collect a final summary when early stopping would use rounded log rows.
   Gap-based stopping requires finite primal solutions at both endpoints.
   A time limit can still interrupt a solve before a solution is found.
2. With the symbolic extra, AutoBounds attempts exact affine projection
   for point solves and subsampling with at least 64 expected group evaluations, counting the full sample
   and requested subsamples. This threshold is a runtime heuristic.
   Groups that have the same observed arms share one formula across draws.
   A single worker derives the selected formulas under one time budget.
   By default the derivation budget is 5 ms per expected evaluation, with
   a minimum of 2 seconds and a maximum of 300 seconds. Set
   `symbolic_timeout` in seconds to override it. A supplied `maxtime`
   also caps the derivation budget.

Use `strata_solver="numeric"` to skip projection, or
`strata_solver="symbolic"` to attempt it even for small batches.
Both symbolic modes fall back to numerical solves. The formula needs one
raw categorical table containing every observed DAG variable. The current
search limits are 256 cells per group and two million cells across groups.
Requests for endpoint models (`return_dgps=True`) use SCIP.

The projection checks exact integer-scaled compatibility equalities,
inequalities and endpoint ordering. When the model factors out an observed
exogenous root, each formula keeps its full margin but only imposes conditional
data constraints for levels present in the group. An absent arm leaves its
responses unrestricted by data. AutoBounds derives formulas for the four most
frequent sets of observed levels, or all sets if there are fewer. For a binary
root, subsampling also prepares both single-arm formulas. Other patterns and
groups that fail compatibility checks go to SCIP, preserving infeasibility detection
and the existing subsample repair policy. The symbolic shortcut changes
how endpoints are computed. The timing benchmarks below explicitly request subsampling.

```python
result = problem.solve(ci=True, seed=42)
print(result["strata"])  # full-sample groups by solution method
print(result["ci method"])
```

## Reproduction

Install the inference and symbolic extras. Run from the repository root.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m examples.discrete_adjustment --strata 2 8 32 128 500
python -m examples.discrete_adjustment --strata 128 500 --solver numeric \
  --output reports/discrete-adjustment-numeric.csv
for mode in auto numeric; do
  python -m examples.discrete_adjustment --strata 32 --models identified \
    --draws 30 --solver "$mode" --output "reports/discrete-adjustment-ci-$mode.csv"
done
python -m examples.discrete_adjustment --strata 32 --models identified \
  --draws 1000 --output reports/discrete-adjustment-ci-1000.csv
python -m pytest -q tests/test_discrete_adjustment.py
```

The [automatic run](../reports/discrete-adjustment.csv) uses seed 42 and
unequal group sizes. Each cell below is elapsed seconds for one point
estimate, including model setup and worker startup. Data generation and
reference calculations are excluded. Sample size increases with the
number of strata. Timings depend on hardware and concurrent load.

| Model | 32 groups, original | 32 groups, auto | 500 groups, numeric | 500 groups, auto |
|---|---:|---:|---:|---:|
| Identified ATE | 13.58 | 0.79 | 4.97 | 0.69 |
| Missing treated arm in some groups | 13.75 | 0.75 | 4.90 | 0.67 |
| Binary instrumental variable | 13.82 | 0.86 | 6.55 | 0.73 |

The [original run](../reports/discrete-adjustment-baseline.csv) predates
worker reuse. The [numeric run](../reports/discrete-adjustment-numeric.csv)
uses persistent workers. At 32 groups auto used workers only. At 500 groups
it evaluated all three models symbolically, including the 167 groups
missing a treatment arm in the sparse case.

For the first two rows the reference uses observed arm means, allowing
each unobserved binary mean to range from zero to one. The IV generator
pairs each response type with both instrument values, ensuring compatibility.
A separate SciPy HiGHS linear program enumerates all 16 binary response types
per group. Across all 15 automatic cases the largest absolute error in either
endpoint, primal or dual, was below 3e-16. The script fails above 1e-6.

For the identified model with 32 groups and 30 draws,
[auto](../reports/discrete-adjustment-ci-auto.csv) took 0.90 seconds and
[numeric](../reports/discrete-adjustment-ci-numeric.csv) took 9.43 seconds.
Both returned a 95% interval of approximately [0.34951, 0.40607]. Thirty
draws are only a timing check. A [1,000-draw run](../reports/discrete-adjustment-ci-1000.csv)
took 8.87 seconds and returned [0.35072, 0.41570]. The tests also compare
interval endpoints against hand-standardized subsamples. These checks do
not measure coverage.

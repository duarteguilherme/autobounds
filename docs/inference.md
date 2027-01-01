# Confidence intervals

`causalProblem.solve(ci=True)` selects an inference method automatically for
a single discrete problem. It looks for symbolic bounds for up to 300
seconds. AutoBounds uses Fang–Santos directional inference only for verified
affine programs and linear-fractional targets with a well-separated,
point-identified positive denominator. Multilinear targets default to
corrected subsampling. For stable vertex families, the separate conservative
vertex-wise method is available with `ci_method="vertex_delta"`. Inspect
`result["inference"]["calibration"]` for directional runs. If symbolic derivation
times out, is unsupported, or lacks the `symbolic` extra, AutoBounds uses
corrected numerical subsampling. When empirical frequencies violate the model,
affine directional inference warns and returns symbolic estimates with
`result["empirically_compatible"] == False`. Sampling variation can cause a
violation. Formal testing is planned through Ablation. Numerical subsampling
still requires feasible full-sample bounds.

```python
result = problem.solve(ci=True, symbolic_timeout=300, seed=42)
print(result["ci method"], result["inference"])
```

Use `ci_method="directional_delta"` to require Fang–Santos inference or
`ci_method="recentered_subsampling"` to skip symbolic search. Providing
subsampling-specific options such as `subsample_size`, `failure_policy` or
`rep_seeds` also selects subsampling. See the [directional inference
guide](directional.md) for sampling assumptions, ties and coverage limits.

## Automatic covariate adjustment

With baseline covariates, `read_data` now defaults to `adjustment="auto"`.
It uses observed frequencies for a few groups or many well-populated
groups. For many thin groups, including typical continuous covariates,
it can select a joint multinomial logit. AutoBounds warns when it selects
regression because this assumes a correctly specified model. Check the
[selection rule and limitations](discrete-adjustment.md#automatic-selection).

```python
problem = causalProblem(DAG("D -> Y"))
problem.read_data(data, covariates=["age", "region"])
problem.set_ate("D", "Y")
result = problem.solve(ci=True, covariate_target="population", seed=42)
print(result["adjustment"], result["adjustment_reason"], result["ci method"])
```

Set the target explicitly to keep it the same across estimators. Observed
frequencies default to fixed shares and regression defaults to population
shares. Use the following overrides to prespecify the estimator.

## Discrete covariate adjustment

Use baseline variables as external strata when the same causal graph applies
within each group and assumptions do not link groups.

**Check for sparse groups before interpreting confidence intervals.**
Discrete adjustment works in many settings, including the point-identified,
instrumental-variable and missing-treatment-arm examples in our benchmarks.
Reliable subsampling inference with sparse groups remains an open problem.
Even a large sample can contain very few observations for some combinations
of covariates and treatment. See [how to check sparsity](discrete-adjustment.md#check-for-sparse-groups).

```python
problem = causalProblem(DAG("D -> Y"))
problem.read_data(raw=data, covariates=["age_group", "region"], adjustment="empirical")
problem.set_ate("D", "Y")
result = problem.solve()
```

AutoBounds weights each group's bounds by its full-sample share. The default
`strata_solver="auto"` reuses SCIP workers and, with the symbolic extra,
tries shared formulas for large batches. Check `result["strata"]` for
the counts of symbolic and numerical full-sample groups.

For intervals, `covariate_target="fixed"` conditions on those shares by
default. Use `problem.solve(ci=True, covariate_target="population")` for
uncertainty in the group shares. With adequate cell counts and shared
affine bounds, automatic inference uses ordinary delta for smooth endpoints
and Fang–Santos directional delta near ties. Other cases use corrected
subsampling. For sparse groups, consider
`problem.solve(ci=True, ci_method="projection")` for simultaneous
Clopper–Pearson projection. Population projection also requires a prespecified
support table. For eligible affine bounds, `problem.solve(crossfit=True)`
adds held-out endpoint estimates. See the [adjustment guide and
benchmarks](discrete-adjustment.md) for the estimands and limitations.

## Regression adjustment

For continuous or sparse baseline covariates, opt into model-based
standardization with the same problem interface.

```python
problem = causalProblem(DAG("D -> Y"))
problem.read_data(data, covariates=["age", "income"], adjustment="gcomp")
problem.set_ate("D", "Y")
result = problem.solve(ci=True, seed=42)
print(result["ci method"], result["inference"])
```

The built-in joint multinomial logit uses ordinary delta inference for
smooth affine envelopes and directional inference near ties. Numerical
bounds and custom classifiers use subsampling with refitting. Regression
can extrapolate into unsupported cells. Read the [g-computation guide](gcomp.md)
for the assumptions, scikit-learn interface and failure diagnostics.
The [coverage study](gcomp-coverage.md) reports frequent fit failures
in small samples with sparse groups or weak overlap. Optional
[experimental pooling](gcomp.md#experimental-pooling) compares
point estimates when a shared affine formula is available.

## Projection
For raw discrete samples from a common population, use
`result = problem.solve(ci=True, ci_method="projection", alpha=0.05)`
for Clopper–Pearson projection. Install the `inference` extra for SciPy and Clarabel.
Projection uses `solver="auto"` by default. It tries Clarabel on verified affine
programs and uses SCIP for other models or inconclusive solves. Check
`result["solver"]` to see which solver returned the interval. Set
`projection_method="kl"` for an asymptotic joint multinomial likelihood
region across independent samples. Sparse cells can impair its coverage.
Combine observational samples with randomized arms by calling
`problem.read_data(raw=observational)` and
`problem.read_data(raw=experiment, do=["A", "B"])` before solving.
Check `result["status"]`, `result["outer"]` and `result["sources"]`. See the
[factorial example](../examples/factorial_projection.py) and the
[coverage and timing comparison](projection.md).

## Minimum-KL repair for subsampling

For one raw discrete sample, use
`problem.solve(ci=True, ci_method="kl_subsampling", seed=42)`.
This option screens the full sample, fits compatible probabilities by
minimum KL when needed, and uses a common cutoff for both endpoints.
See [the procedure and returned diagnostics](kl-subsampling.md).

## Subsampling

A verbose run explains the default method, sampling assumptions and
coverage limitations. Use `verbose_result=False` to hide this explanation.
If any draws use relaxed assumptions or fail, AutoBounds issues one
summary `UserWarning` even in quiet mode.

For programmatic use, `result["inference"]` contains the method, settings,
assumptions, coverage note and alternative projection options. Check
`result["fallback_draws"]` and `result["unresolved_draws"]` for what happened
during the run. See the [projection guide](projection.md) for the
assumptions behind each alternative.

By default, `failure_policy="iis"` keeps the full-sample model intact. If
the full sample has no usable bounds, inference stops. For an unsuccessful
draw, AutoBounds replays the same rows and asks SCIP for an irreducible
infeasible subsystem (`generateIIS`) only after confirming infeasibility.
The empirical probabilities, graph restrictions, probability axioms and
estimand stay fixed. Only explicit calls to `add_assumption`, `add_constraint`
and `set_p_to_zero` are eligible for removal. For stratified data the
fallback runs separately within each stratum.

When several declarations appear in a conflict, AutoBounds temporarily
removes the most recent one and checks again. An IIS can be nonunique.
This rule does not identify a false assumption or guarantee the fewest
removals. Inspect `fallback_draws`, `unresolved_draws` and `iis_diagnostics`.
Each diagnostic gives the draw seed and the solves in replay order.
The numbers in `conflicts` and `dropped` index `assumption_order` starting
at one. A dropped declaration can still leave the draw unresolved.

If SCIP cannot certify an IIS, no eligible declaration remains, or the
installed PySCIPOpt lacks `generateIIS`, unresolved draws count as infinite
inward errors in both tails. With any unresolved draws, the interval uses
empirical order statistics. For example, 26 unresolved draws out of 1,000
force the 95% interval to the supplied limits, or to [-1, 1] for
`set_ate` and unbounded endpoints for other estimands without limits.
Use `failure_policy="discard"` for the previous behavior of excluding failed
draws without retrying. Relaxation changes the model for affected draws.
Coverage can be sensitive to binding assumptions and is not guaranteed.

Recentered subsampling applies a finite-population correction by default.
Drawing `b` rows from `n` without replacement reduces the variability of
the subsample mean about the full mean by a variance factor of `1 - b/n`.
For each bound the corrected root is
`sqrt(b / (1 - b/n)) * (theta_b - theta_n)`. The interval calculation
takes quantiles of this root and divides by `sqrt(n)`. For example,
when `b = 25` and `n = 100`, the quantile adjustments are about 15.5%
larger in magnitude than under the previous scaling.

This adjustment preserves the full-data point estimates. For nonlinear
bounds it is a first-order approximation and does not guarantee finite-sample
coverage. The workflow uses realized row counts pooled across raw datasets
and strata. A single pooled multiplier is approximate when sampling fractions
differ. Fixed summary tables do not contribute to the sample counts.

Important options:

- `nsamples` (default `1000`) sets the replication count.
- `subsample_rate` (default `0.7`) gives `b = max(1, floor(n**subsample_rate))`
  per raw dataset before any stratified allocation.
- `subsample_size` overrides the rate. With correction enabled, use a
  positive size strictly smaller than each raw dataset. Stratification
  may increase the realized size to preserve observed covariate levels.
- `finite_population_correction=False` reproduces the previous
  `sqrt(b)` root. Use identical `rep_seeds` to compare the two scalings.

The results report `sample size n`, `subsample size b`, `finite population
correction` and `subsampling multiplier`. The multiplier maps raw endpoint
deviations to the full-sample scale, including the final division by `sqrt(n)`.

Example:

```python
result = problem.solve(
    ci=True,
    nsamples=300,
    subsample_rate=0.7,
    ci_method="recentered_subsampling",
    verbose_optimizer=False,
    verbose_result=False,
)
```

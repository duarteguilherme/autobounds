# Directional delta inference

For a single discrete problem, `problem.solve(ci=True)` and
`ci_method="auto"` try deriving symbolic envelopes before numerical
subsampling. Install `autobounds[symbolic]` for the exact GMP/cdd backend.
The search runs in a separate process. In a Python script put calls to
`solve` under an `if __name__ == "__main__":` guard.

The default `symbolic_timeout=300` is in seconds. It limits symbolic
search, independently of the numerical solver's `maxtime`. Set it to zero
to skip the search. Verbose output announces the attempt and the method
selected. With `verbose_result=False`, inspect `result["ci method"]` and
`result["inference"]`. A failed automatic attempt records
`result["inference"]["symbolic_fallback"]`. Specifying
`ci_method="directional_delta"` requires a verified affine or linear-fractional
solution and raises an error if Fang–Santos inference is unsupported.
Multilinear targets go directly to numerical subsampling after classification.
Explicit projection,
KL subsampling and recentered subsampling skip the search. Subsampling
controls (replication seeds, returned draws, sample size or rate, failure
policy, correction and worker settings) select numerical subsampling in
automatic mode.

## What qualifies

The solver retains the cell probabilities as symbolic variables.
It first checks whether the equations, inequalities and objective are jointly affine.
Supported nonlinear targets have additional checks below.
A model that becomes linear only after substituting the sample may fail
this check. For one observed exogenous root, the solver can use its marginal
and the conditional tables of the other variables. The independence of
the root justifies the corresponding intervention. Compatibility
equalities, inequalities and endpoint ordering for affine envelopes are checked at the exact
empirical frequencies.

### Empirical compatibility and testing

If the empirical frequencies violate a restriction, AutoBounds emits a
`UserWarning` even with `verbose_result=False`. It continues directional
inference on the same symbolic formulas without relaxing assumptions.
Check `result["empirically_compatible"]`. The
`result["inference"]["compatibility_violations"]` entry counts violated
equalities and inequalities and flags crossed point estimates.

Outside the compatibility region, the endpoint estimates evaluate a
particular extension of the formulas. They cannot be interpreted as sharp
bounds attained by laws fitting the empirical table. Formulas equivalent
on compatible distributions can disagree elsewhere. The software preserves
the original endpoint order. If a lower confidence endpoint exceeds its
upper endpoint, the corresponding confidence set is empty.

Sampling variation alone can produce empirical incompatibility.
`result["inference"]["model_test_performed"]` is false. No p-value or
statistical rejection follows from this check. Formal model testing is
planned through Ablation. Numerical subsampling still requires usable
full-sample bounds.

Use independent samples of iid discrete observations. For randomized data
use independent observations within each arm conditional on arm sizes.
The code uses the multinomial covariance within each table. For a root
margin and its conditional tables, the first-order errors are uncorrelated
because each conditional score has mean zero given the root. Do not use
overlapping samples, survey weights or cluster dependence with this
calibration. Empty empirical cells, conditional input via `cond`, summary
tables and separate covariate adjustment are outside this path.
Covariates have dedicated delta methods for [observed group frequencies](discrete-adjustment.md#delta-inference)
and [joint multinomial regression](gcomp.md).
Numerical subsampling has its own data requirements.

## Fractional and multilinear targets

For a ratio declared with `set_estimand(numerator, div=denominator)`, the
automatic path requires an affine numerator and denominator, affine
constraints, and an exact point-identified positive denominator. It
projects the numerator and denominator separately. Each numerator bound
is divided by the same denominator. Differentiating the resulting ratios
jointly preserves their dependence on the same empirical cells. For
example, a complier effect with no defiers can qualify when the data
identify the complier share. The share must be well separated from zero.
A weak instrument can defeat this approximation.

For a multi-affine target over independent response polytopes,
`ci_method="vertex_delta"` explicitly requests a separate conservative
method using the full response representation. It checks
the validity region for each vertex before combining independent factors.
It requires locally stable candidate families. A tie between feasible
objective values is allowed. A switch in vertex feasibility is different
because a formula can cease to apply after a small perturbation. The
solver removes simplex identities, then screens nonconstant guard slacks
and ratio denominators against `kappa` times their estimated standard errors.
This screen is a heuristic. The explicit vertex method raises
`UnsupportedModelError` for uncertain signs, unsupported restrictions
or more than 10,000 vertex combinations. Nonlinear targets with custom
objective limits use the numerical path in automatic mode.

Existing `ParametricBounds` and `MultilinearBounds` have a
`directional_ci(tables, seed=42)` method. The former requires affine
or linear-fractional candidates. The latter explicitly selects the
vertex-wise calculation and reports `ci method` as `vertex_delta`.
Supply one dictionary of
positive integer counts per independent multinomial table, including
each symbolic label once. Use `None` for a residual category that has
no label in the formula. For the binary chain in the README with four
separate experimental arms, one possible input is

```python
result = bounds.directional_ci([
    {"m0": 200, None: 800}, {"m1": 700, None: 300},
    {"y0": 300, None: 700}, {"y1": 900, None: 100},
])
```

Keep dependent cells in the same table. This direct API requires a
compatible input and a supported local formula. It cannot fall back to
a numerical model because the symbolic result has no raw-data replay.
For parametric formulas, the procedure checks target coefficient signs
before differentiating their ratios.

## Selection and calibration

Write each endpoint in the direction of inward error. For affine and
positive-denominator fractional envelopes, L and −U are maxima of
smooth functions. For each maximum, select a maximizing row and
retain every row whose gap to that row is at most `kappa` times the estimated
standard error of their difference. Exact ties stay in the set. By default
`kappa = sqrt(log(n_min))`, where n_min is the smallest table size. This
choice grows slowly and its ratio to the square root of n_min vanishes.
A fixed user-supplied `kappa` does not have that asymptotic property.

For each Gaussian draw, take the maximum linear perturbation among retained
rows on each side. The same Gaussian vector drives both endpoints. The
97.5th and 99th percentiles, floored at zero, give separate one-sided
expansions for the 95% and 98% intervals for the entire identified set.
These use Bonferroni allocation. The default is 10,000 Gaussian draws,
compared with 1,000 numerical subsamples on fallback. Set `nsamples` to
override the count and `seed` for reproducibility. Very small draw counts
make tail quantiles unreliable.

### Optional vertex method and near ties

For vertex envelopes L and −U are **minima**. If i is any true minimizing
vertex, the estimated minimum minus the true minimum is at most the
estimation error for vertex i, provided its formula remains feasible.
The solver uses the largest marginal Gaussian cutoff among the
near-minimizers on each side. This protects against uncertainty about
which vertex minimizes the target. It can be conservative at ties.
This variant uses analytic Gaussian quantiles and reports
`calibration="largest_marginal"` and `draws=0` under `result["inference"]`.
The other path reports `calibration="gaussian_max"`.

[Paired simulation](../examples/directional_nonlinear.py) with 2,000
samples per design, 4,000 observations per table and nominal 95% coverage
gave the following simultaneous coverage of both population endpoints.
The script uses analytic gradients for the known binary formulas and
the production calibration. It holds the local vertex regions fixed and
does not measure the automatic fallback rule.

| Design | Current cutoff | Treating near-minima as exact ties |
|---|---:|---:|
| Conditional risk | 95.35% | N/A |
| Product of positive response probabilities | 95.00% | 94.80% |
| Exactly one positive response, tied | 100.00% | 94.65% |
| Exactly one positive response, near tie | 100.00% | 56.50% |

The last two designs use experimental risks (.2,.6,.2,.6) and
(.2,.61,.2,.6). A simulated minimum over nearly active gradients
can have a much smaller upper quantile than the error of the true
minimizer. The last column illustrates why this procedure is excluded
from the automatic path.

## Scope of the guarantee

The argument uses a fixed finite family of locally smooth expressions, a joint
Gaussian approximation with consistently estimated covariance, and regular
critical quantiles. Stable positive cell probabilities and growing sample
sizes with nonvanishing relative shares support this approximation. A tie
between expressions is allowed. A vanishing variance, a discontinuous
critical quantile, or an empirical distribution outside the model requires
separate analysis. Observing positive counts cannot establish these
population conditions.

[Fang and Santos](https://arxiv.org/abs/1404.3763) establish directional
bootstrap consistency and local size control under additional conditions.
[Andrews and Soares](https://doi.org/10.3982/ECTA7502) establish uniform
asymptotic results for their generalized moment selection procedures.
The near-binding rule here borrows the selection idea. Uniform coverage
of this implementation, including its feasibility checks and automatic
method selection, has not been established. See the [projection guide](projection.md)
for a simultaneous finite-sample alternative under its sampling assumptions.

## Two boundary examples

Run [the boundary examples](../examples/directional_boundaries.py) with
the symbolic extra. The first example isolates Gaussian calibration by
using a single affine expression. The second isolates model feasibility.

For one experimental arm with a binary outcome, the estimated risk is K/n.
Along the sequence p = 5/n, the ideal Gaussian 95% upper endpoint is
`(K + 1.96 sqrt(K(1-K/n)))/n`. At K = 1 and K = 2 both cells have
observations, but the endpoint is below 5/n. At n = 1,000 those two counts
alone occur with probability 11.74%. Their limiting probability is
17.5 exp(−5), about 11.79%. Even perfect handling of zero counts cannot
restore 95% coverage along this sequence. The calculation uses the exact
Gaussian quantile in place of a simulated one.

For a binary instrument Z, treatment D and outcome Y, impose random
assignment, exclusion and no defiers. The population distributions of
(D,Y) in order (00,01,10,11) can be (.35,.25,.20,.20) under Z = 0 and
(.25,.15,.40,.20) under Z = 1. The sharp ATE bounds are [−.45,.35].
Monotonicity requires the probability of (11) to be weakly higher
under Z = 1. At this population the inequality binds. With 500 independent
observations per arm the two (11) counts are independent Binomial(500,.20).
The probability of a strict reversal is half of one minus the tie probability,
or 48.42%. This gives a lower bound on the probability of an empirical compatibility
warning. The example still returns symbolic endpoint estimates.

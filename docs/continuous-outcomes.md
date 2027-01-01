# Bounds on a continuous outcome

Use a fixed support when the outcome has defensible lower and upper limits
under both interventions. For example, a score might range from 0 to 100.
A sample of observed scores alone cannot establish those limits.

```python
import pandas as pd
from autobounds import DAG, causalProblem

problem = causalProblem(
    DAG("D -> Y"),
    continuous_outcome="Y",
    outcome_range=(0, 100),
    continuous_bins=5,
)
problem.read_data(pd.DataFrame({"D": [0, 0, 1, 1], "Y": [5, 25, 45, 85]}))
problem.set_ate("D", "Y")
result = problem.solve(verbose_result=False)
print(result["point lb dual"], result["point ub dual"])  # 30, 70
print(result["bin_edges"])  # [0, 20, 40, 60, 80, 100]
```

Use raw rows with `read_data` or `load_data(raw=...)`. In a script run
the solve under a main guard. With `continuous_outcome=True`, call
`set_ate` before reading the data so the outcome name is available.

## Choose a grid

* `outcome_range=(0, 100)` creates five equal-width bins by default.
  Set `continuous_bins` to any integer of at least two.
* `bin_edges=[0, 10, 30, 60, 100]` defines four intervals with the same
  support. Supply the full sequence including both outer limits. If also
  supplied, the range and bin count must match the grid.
* An internal boundary belongs to the bin on its right. The final endpoint
  belongs to the last bin. Empty bins retain their place in the model.
  Missing, nonfinite and out-of-range outcomes raise errors.
* Without a fixed grid, the legacy default groups observations near
  empirical quantiles and scores each group at the midpoint of its observed
  extrema. Ties stay together, so the actual bin count can be smaller than
  requested. A constant sample or multiple data sources require a fixed grid.

## Joint optimization

A fixed grid selects `continuous_method="joint"` by default. Write L and U
for the lower and upper edges of the bin containing a potential outcome.
AutoBounds solves the following two objectives over the same constraints.

```text
lower = min E[L(Y(1)) − U(Y(0))]
upper = max E[U(Y(1)) − L(Y(0))]
```

Each endpoint uses one common response distribution for the two treatment
arms. This preserves restrictions linking the arms. In the example above
the treated mean lies between 60 and 80, and the control mean between 10
and 30. The minimum difference is 60 − 30 and the maximum is 80 − 10.
The original unbinned difference in observed means is 50.

For each potential outcome, the lower edge is at most the actual value and
the upper edge is at least the actual value. Consequently the continuous
effect lies inside the population interval whenever the declared support
is correct and the true coarsened law satisfies the model. This is an
outer bound. It may lose information available in the original observations.
For example, a randomized difference in means can be estimated directly
without binning. Use a terminal outcome and ensure any additional
restrictions make sense for the bin codes. Coarsening an intermediate
variable can invalidate the causal assumptions for its descendants.

## Alternatives and interpretation

| Method | Calculation |
|---|---|
| `joint` | Asymmetric scores and a shared model. Requires a declared grid or range. |
| `ymax_ymin` | Same corrected objectives. With no declared grid, uses the observed extrema in each group as an approximation. |
| `midpoint` | Mean contrast for the midpoint-coded outcome. May exclude the original effect. |
| `conservative` | Optimizes treated and control means separately. Can give wider bounds. |
| `conservative_threshold` | Combines separate binary threshold bounds. Assumptions must remain valid at each cut. |

Inspect `outcome_interpretation`, `continuous_method`, `continuous_bins`,
`outcome_range` and `bin_edges` in the result. The last two are null for
sample-derived groups. Midpoint results are labeled `midpoint_approximation`.
The other methods report `outer_bounds` for fixed grids and
`sample_extrema_approximation` otherwise.

## Confidence intervals for a fixed grid

Choose the grid before looking at the sample. For example, if a score is
bounded between 0 and 100, the following code uses five fixed intervals.
Here `data` contains individual observations with columns `D` and `Y`.

```python
problem = causalProblem(DAG("D -> Y"), continuous_outcome="Y",
                        outcome_range=(0, 100), continuous_bins=5)
problem.read_data(data)
problem.set_ate("D", "Y")
result = problem.solve(ci=True, seed=714)
print(result["ci method"])
print(result["2.5% lb bounds"], result["97.5% ub bounds"])
```

The nominal 95% interval aims to cover **both population outer endpoints**.
The continuous ATE lies between them under the support and model assumptions.
AutoBounds allocates 2.5% error to each side by Bonferroni. For 98%, use
`1% lb bounds` and `99% ub bounds`. The limits respect the largest possible
effect implied by the support. Neither method guarantees uniform coverage.

* With `ci_method="auto"`, both objectives share a symbolic search budget
  of 300 seconds. When both have eligible affine formulas and the required
  cells are populated, Fang–Santos directional delta inference uses common
  Gaussian draws. This relies on independent observations, stable positive
  probabilities and locally stable formulas. Near ties and rare cells can
  affect accuracy.
* If either formula is unavailable or the search times out, both objectives
  use the same row subsamples with recentering and a finite-sample correction.
  This relies on a stable limiting distribution and an appropriate subsample
  size. Use `symbolic_timeout=0` to skip the search. Subsampling-specific
  controls also select subsampling. An explicit `ci_method="directional_delta"`
  raises an error when unavailable.
* With discrete covariates, the default holds stratum weights fixed.
  Use `covariate_target="population"` to include uncertainty in their shares.
  The [simulation](continuous-coverage.md) covers unadjusted examples only.
* Inspect `result["inference"]` for the target, calibration, and each
  endpoint's assumptions and fallback reason. The full component reports in
  `result["weighted_results"]` include any subsample relaxations and failed
  draws. Empirical compatibility diagnostics do not constitute a model test.

Data-dependent edges or extrema introduce additional uncertainty that these
calculations omit. Midpoint intervals apply to the coded response. The two
conservative methods combine separate fits without joint calibration.
Projection and KL subsampling are unavailable for continuous outcomes.

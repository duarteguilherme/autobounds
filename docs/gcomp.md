# Regression adjustment for causal bounds

Use `adjustment="gcomp"` when you want a regression model to share
information across covariate values. The existing `read_data` and `solve`
interface remains in place. Omitting `adjustment` enables
[automatic selection](discrete-adjustment.md#automatic-selection).
Use `adjustment="gcomp"` explicitly for a custom or sequential estimator.

## Fit a joint model

Install the inference extra for the built-in unpenalized multinomial logit,
the symbolic extra for affine delta inference, and the sklearn extra if
you supply scikit-learn estimators.

```sh
python -m pip install '.[inference,symbolic,sklearn]'
```

Supply one complete observational DataFrame or CSV containing all observed
DAG nodes and the external baseline covariates. The DAG and assumptions
must hold separately given the covariates. For example, the graph below
assumes treatment is unconfounded conditional on age and region.

```python
from autobounds import DAG, causalProblem

problem = causalProblem(DAG("D -> Y"))
problem.read_data(data, covariates=["age", "region"], adjustment="gcomp")
problem.set_ate("D", "Y")
result = problem.solve(ci=True, seed=42)
print(result["point lb dual"], result["point ub dual"])
print(result["2.5% lb bounds"], result["97.5% ub bounds"])
print(result["ci method"], result["inference"])
```

The model predicts the joint distribution of all observed DAG variables
at each baseline vector. Numeric predictors enter linearly on the logit
scale. Strings and categorical columns get reference-level dummy coding.
Cast integer category labels to categorical dtype if they should enter as
factors. The fit includes an intercept and scales nonconstant predictors.
AutoBounds evaluates the conditional bounds and averages the endpoints
over the observed rows. Only additive targets are supported. Explicit
ratios, conditional estimands and products of marginal probabilities are
rejected. The sample used for standardization must match the target.

**Check support first.** This model extrapolates into empty combinations
of baseline values and treatment. A strictly positive fitted probability
does not establish overlap. Inspect the data and `minimum_cell_probability`
and assess whether pooling is defensible. A joint fit requires every
observed-variable response category somewhere in the training data.
Missing classes, singular designs and unstable fits can prevent estimation.
If structural zeros are essential, consider empirical adjustment.

A valid probability table can still violate a causal restriction. AutoBounds
checks compatibility with the projected constraints or solves the fitted
model numerically. It rejects unusable full-sample predictions. It does not
discard incompatible groups or silently relax the causal assumptions.

## Supply a classifier

```python
from sklearn.ensemble import RandomForestClassifier

problem = causalProblem(DAG("D -> Y"))
problem.read_data(
    numeric_data, covariates=["age", "income"], adjustment="gcomp",
    estimator=RandomForestClassifier(n_estimators=100, random_state=7),
)
problem.set_ate("D", "Y")
bounds = problem.solve()
```

The estimator receives a DataFrame and integer class labels. It must
implement `fit(X, y)`, `predict_proba(X)` and expose `classes_` after fitting.
The class column order is checked. Joint labels index the Cartesian product
of the DAG columns in input order, with the last column varying fastest.
Results report this order in `cell_order`. Estimators are cloned or copied
before each fit. Supply preprocessing as part of a pipeline and set the
estimator's random state separately from the subsampling seed.

For a sequential factorization, supply one classifier for all nodes or
a dictionary keyed by observed DAG node. Each regression conditions on
the covariates and **all** preceding observed nodes in topological order.
Previous levels use indicator columns such as `D=1`. The chain rule combines
the predicted probabilities. This can reduce the number of classes per
regression. It still enumerates the joint table during prediction.

```python
from sklearn.linear_model import LogisticRegression

problem = causalProblem(DAG("D -> Y"))
problem.read_data(
    numeric_data, covariates=["age", "income"], adjustment="gcomp",
    factorization="sequential",
    estimator={"D": LogisticRegression(), "Y": LogisticRegression()},
)
problem.set_ate("D", "Y")
bounds = problem.solve()
```

## Inference

For g-computation the default `covariate_target="population"` includes
sampling variation of the empirical covariate mix. Choose `"fixed"` to
standardize to the original rows in every fit and omit that composition
term. This choice is separate from the empirical stratification default.

| Situation under `ci_method="auto"` | Interval procedure |
|---|---|
| Built-in joint logit, supported affine projection, separated branches | Ordinary delta method |
| Same fit, multiple near-active expressions with distinct gradients | Fang–Santos directional delta approximation |
| Numerical bounds, sequential fits or supplied classifiers | Corrected whole-row subsampling with model refitting |

The delta methods use the joint sandwich covariance of the logit scores
and, for a population target, the row-specific endpoint deviations.
Derivatives include the normalization of conditional tables. A candidate
is near-active when its gap is within `kappa` contrast standard errors,
with default `sqrt(log(n))`. Directional inference draws one shared Gaussian
vector per replicate. It takes the maximum gradient perturbation within
each row for the lower bound and the minimum for the upper bound, then
averages. Intervals use one-sided inward errors with Bonferroni allocation
across endpoints. The approximation is pointwise and can be conservative
near ties. It requires a correctly specified regular finite-dimensional fit,
stable support, compatible predictions and independent observations.
No uniform coverage guarantee is claimed. In the [coverage study](gcomp-coverage.md),
the joint logit failed on over three quarters of the samples of size 100
with a rare group or weak overlap. In a separate exact-tie design with
100 observations, nominal 95% directional intervals covered the entire
identified set in 92.4% of 2,000 follow-up samples. For discrete covariates
with sparse cells or ties, consider [simultaneous projection](discrete-adjustment.md#simultaneous-projection-for-sparse-groups)
under the stratified model.

Use `ci_method="delta"` to require separated branches or
`ci_method="directional_delta"` to require the directional calculation.
`symbolic_timeout` limits derivation time in seconds, default 300.
`strata_solver="numeric"` skips derivation. Without a usable affine
projection, AutoBounds warns before numerical inference begins. Each
successful refit needs two SCIP optimizations per distinct fitted table.
For example, 1,000 draws with 630 distinct tables each require 1,260,000
endpoint solves in addition to the original fit. Use `progress=True` to
track completed draws.

Use `ci_method="recentered_subsampling"` to request refits explicitly.
Subsampling-specific controls such as `subsample_size` also select it.
Each draw samples whole rows without replacement, fits a fresh model,
then evaluates on the sampled rows for population inference or on all
original covariates for fixed inference. The default
`failure_policy="conservative"` counts failed refits against both tails.
Inspect `refit_failures` and `unresolved_draws`. Many failures can give
uninformative intervals. IIS relaxation, projection and cross-fitting
are unavailable within the regression workflow.

Even a supplied scikit-learn logistic classifier can use penalties or a
different design. AutoBounds does not assign it the built-in logit score.
Refitting a generic estimator requires a suitable root-n limit and valid
subsampling approximation. Flexible learning, regularization bias and
sparse data may violate these assumptions. The estimator interface alone
does not establish inferential validity.

## Experimental pooling

For a point estimate with a shared affine symbolic formula, compare the
usual adjusted bounds with bounds obtained by averaging fitted predictions
before choosing the lower and upper formulas. Use the first example with
`age` and `region` as baseline covariates.

```python
result = problem.solve(experimental_pooling=True)
print(result["experimental_pooling"])  # one group
by_region = problem.solve(experimental_pooling=["region"])
print(by_region["experimental_pooling"])  # one group per observed region
```

The top-level estimates always use full adjustment. The experimental
dictionary contains `lower`, `upper`, `groups` and `group_by`. All covariates
remain in the regression. Grouping uses exact values of the listed baseline
columns. Each target row receives equal weight. AutoBounds checks each
row for compatibility and averages each affine expression within groups
after any required arm normalization. It then selects the best expression
for each endpoint and averages across groups by their sample shares.

Pooling can widen the interval and may leave it unchanged. These are
[exploratory point estimates](gcomp-pooling.md). The comparison requires
the symbolic extra, positive predicted probabilities for any normalized
arms, and a supported affine projection. It rejects numerical fallback and
`ci=True`. Omit the option to run ordinary inference.

# Autobounds

AutoBounds is a Python package for computing partial identification bounds on causal effects in discrete models.

Developed by researchers at the University of Pennsylvania, Johns Hopkins University, and Princeton University, Autobounds leverages polynomial programming and dual relaxation techniques to compute the sharpest possible bounds on causal effects, even when data is incomplete or mismeasured. You can learn more in their research paper.

This tool is particularly valuable in fields like economics, political science, and epidemiology, where researchers often face challenges such as confounding, selection bias, measurement error, and noncompliance. By automating the process, Autobounds allows for more precise and reliable estimation of causal relationships, facilitating better-informed decision-making.

Install from source with Python 3.10 or newer:

```bash
python -m pip install -e .
```

See [examples](examples/README.md) for current entry points. Historical notebooks
and the old Docker recipe are preserved in [archive](archive/README.md); they
are not supported setup instructions.
The [JASA paper examples](docs/paper_examples.md) reproduce the main IV,
selection, measurement-error, and missing-data applications using the current API.
See the [code audit](docs/code_audit_2026_11_10.md) for validation scope and
the status of fixes and remaining maintenance work.

Development is currently being conducted by Guilherme Duarte, Dean Knox, and Kai Cooper. Code contributions were also made by Lisa Schulze-Bergkamen and Jeremy Zucker.

## For research agents

Use the [AutoBounds skill](skills/autobounds/SKILL.md) for causal analysis
and the [reporting guide](docs/agents.md) for reproducible JSON results.
The [evaluation suite](evals/agent/README.md) includes 12 tasks and two
replayable instrumental-variable analyses.

## API structure

See [architecture and backend contracts](docs/architecture.md) for compilation,
model ownership, supported backend capabilities, and compatibility boundaries.

- `Bounder`: single bounds problem engine (one model/estimand/data solve flow).
- `SymbolicProblem`: exact symbolic bounds for supported linear response models.
- `causalProblem`: orchestrator that can manage one or more bounders.
  - For backward compatibility, single-problem calls on `causalProblem` still work via an implicit default bounder.
  - New code should prefer explicit `Bounder` usage when solving a single problem.

## Point identification

For a complete population table, call
`identify_ate(graph, "X", "Y", table)` from `autobounds`. Adjustment and
standard front-door effects can bypass response enumeration. For an existing
problem with assumptions, use `problem.identify()` to check whether the
compiled objective is constant and the model is feasible. Read `result.value`
when `result.status == "identified"`. See the [worked example and support
conditions](docs/point_identification.md).

## Traditional numerical workflow

Define a causal graph, load observed probabilities, and optimize a causal
estimand. Here X and Y are binary, and U is an unobserved common cause:

```python
import pandas as pd
from autobounds import DAG, causalProblem

dag = DAG("X -> Y, U -> X, U -> Y", unob="U")
problem = causalProblem(dag)
problem.load_data(pd.DataFrame({
    "X": [0, 0, 1, 1],
    "Y": [0, 1, 0, 1],
    "prob": [0.3, 0.2, 0.1, 0.4],  # Joint probabilities P(X,Y).
}))
problem.add_prob_constraints()
problem.set_ate("X", "Y")  # E[Y(X=1)] - E[Y(X=0)].
program = problem.write_program()
result = program.run_scip(verbose=False)
print(result[0]["dual"], result[1]["dual"])  # Approximately -0.3, 0.7.
```

You can inspect constraints with `write_program()` before setting an estimand.
To solve, call `set_ate()` or `set_estimand()` first, then generate a fresh
program. Without observed data, the bounds reflect only the model assumptions.
If SCIP reports "infeasible or unbounded", check both the consistency of the
constraints and whether they bound the objective.

SCIP is the supported numerical backend and requires `pyscipopt`.
The historical Pyomo and Couenne backends are retired; their entry points now
raise `NotImplementedError` directing callers to `run_scip()`. Numerical solver
workers use multiprocessing `spawn` and construct SCIP models inside each worker;
they no longer require `fork`. When running a Python script, put code that starts
solves behind a main guard (including calls to `problem.solve()`):

```python
def main():
    # Build the problem and run the solve here.
    ...

if __name__ == "__main__":
    main()
```

Workers start fresh interpreters. Public interfaces and plotting/statistical
dependencies load on demand to keep numerical worker startup small, but some
startup cost remains. The `maxtime` wall-clock budget includes worker startup. Removal of the
fork requirement does not itself constitute verification on Windows or macOS.

Constant tautologies are recognized exactly from their decimal tokens. False
relations are retained for SCIP to evaluate with its normal feasibility tolerance. For new single-problem
code, `Bounder` can replace `causalProblem` in this example.

### Outcomes with more than two levels

For a discrete outcome, `set_ate("D", "Y")` contrasts the mean under D = 1
with the mean under D = 0. Declare the number of levels in `number_values`.
The default scores are the integer codes 0 through K−1. For binary Y,
this gives the usual risk difference.

Use `outcome_values` when the distances between codes have a different
meaning. The data still contain integer codes. Entry k gives the numerical
score for code k, including when the lowest score is negative.

```python
import pandas as pd
from autobounds import DAG, causalProblem

problem = causalProblem(DAG("D -> Y"), number_values={"Y": 4})
problem.read_data(pd.DataFrame({"D": [0, 0, 1, 1], "Y": [0, 1, 2, 3]}))
problem.set_ate("D", "Y", outcome_values=[0, 10, 50, 100])
result = problem.solve(verbose_result=False)
print(result["point lb dual"], result["point ub dual"])  # 70, 70
```

The two arm means are 75 and 5. With the default codes the difference
would be 2. For unordered categories choose a meaningful contrast. For
example, `outcome_values=[0, 1, 0, 0]` gives the risk difference for
category 1. The same score convention applies to `SymbolicProblem.set_ate`.
The separate `identify_ate` shortcut requires a binary outcome.

### Bounded continuous outcomes

Supply a defensible outcome range or the complete list of bin edges to
obtain joint outer bounds for the mean difference.

```python
problem = causalProblem(DAG("D -> Y"), continuous_outcome="Y",
                        outcome_range=(0, 100), continuous_bins=5)
problem.read_data(data)
problem.set_ate("D", "Y")
result = problem.solve()
print(result["outcome_interpretation"], result["bin_edges"])
```

For unequal intervals use `bin_edges=[0, 10, 30, 60, 100]` in place of
the range and count. With prespecified edges, use `problem.solve(ci=True)`
for paired inference on the two outer bounds. Without a declared grid,
the default remains a midpoint approximation. See
[continuous outcomes](docs/continuous-outcomes.md)
for assumptions, alternative methods and inference limitations.

### Before building a large model

Use `dag.complexity(number_values)` to inspect the size of the full model.
It counts response functions without listing them. For example,

```python
from autobounds import DAG

dag = DAG("Z -> X, X -> Y, U -> X, U -> Y", unob="U")
report = dag.complexity({"X": 3})
print(report["functions"])         # X has 9, Y has 8, Z has 2
print(report["components"])        # X and Y jointly have 72, Z has 2
print(report["total_parameters"])  # 74
```

Each node with K values and R combinations of observed parent values has
K**R response functions. Counts multiply within a latent component and add
across components. These counts precede simplification. They do not predict
solver runtime or peak memory.

The full enumerator (including standalone `Parser`) stops above
1,000,000 total parameters by default. Pass a positive integer as
`max_parameters` to change that budget. Setting `max_parameters=None` removes
the budget and can exhaust memory. Extremely large exponents are rejected
even during counting to avoid allocating enormous integers.

### Reducing response tables for general queries

Both `Bounder` and `causalProblem` default to `response_formulation="auto"`.
Before allocating response types, AutoBounds compares the number of
response types in each district and the size of a fully observed event
with an estimate of the work required for smaller tables. This first
decision uses the graph and variable cardinalities. It keeps full
enumeration for small models where the extra tables would add overhead.

When automatic selection uses marginals, compilation considers the events
in the data, assumptions and objective together. It compares a single
joint table with a tree of overlapping tables for each connected set of
response entries. It counts variables, equations and terms before building
the selected tables. These counts estimate work, not SCIP runtime.
Recompiling after a new assumption updates the plan.
See [response selection](docs/response_selection.md) for the cost model.

The separate `load_data(formulation="auto")` default works with either choice.

Use the same syntax for data, assumptions and objectives. For example,
this compares two responses of a binary outcome with a 40-level parent.

```python
from autobounds import Bounder, DAG

problem = Bounder(DAG("A -> Y"), {"A": 40})
assert problem.response_formulation == "marginal"
problem.add_assumption(problem.p("Y(A=3)=1"), "==", 0.4)
problem.add_assumption(problem.p("Y(A=27)=1"), "==", 0.7)
problem.set_estimand(problem.p("Y(A=3)=0 & Y(A=27)=1"))
bounds = problem.solve()  # [0.3, 0.6]
print(problem.last_response_plan)  # Counts for the last program built
```

Each event evaluates selected entries of deterministic response functions.
At compilation, the solver groups entries that occur together within a
district. A tree decomposition adds entries where needed to cover cycles.
Each table is normalized and neighboring tables agree on their entire
overlap. These tables can always be extended to a joint distribution by
sampling along the tree conditional on the shared entries. Zero-mass
overlaps need no conditioning. Unused responses can be fixed to constants.
Products across independent districts remain in the program.

- `problem.response_formulation` reports the selected mode. Both modes
  preserve independence between response vectors with disjoint latent
  parents, even within a district. See [overlapping latent roots](docs/response_selection.md#overlapping-latent-roots)
  for the exact scope and computational limits of the reduction.
- Pass `response_formulation="full"` for named strata, `is_active` or full
  response witnesses. Pass `response_formulation="marginal"` to request
  the reduction even on small supported graphs. In marginal mode express
  exclusions with `set_p_to_zero(problem.p(...))`. Solver witnesses then
  describe marginal tables.
- In marginal mode the parameter budget applies to table cells and
  referenced event probabilities at compilation. Dense queries can still
  require exponential space. Enumerating missing ancestors can also be
  expensive before the table budget is checked.
- See [the mediation example](examples/five_level_mediation.py) for a
  cross-world query with observational data.

### Automatic selection of data equations

`problem.load_data(table)` uses linear block equations for complete
rectangular observational summaries and keeps the joint formulation
for other inputs. Check `problem.last_formulation` after loading a table.
Use `formulation="joint"` to request the traditional equations or
`formulation="rectangular"` to require the linear replacement.
Explicit zero cells are supported. SCIP still checks feasibility, including
when the objective simplifies to a constant. See the [selection rules,
benchmarks and examples](docs/rectangular.md).

### Inspect solver progress

Install the [plot extra](#optional-features) and use the following inside
the same main guard as the solve.

```python
program.run_scip(verbose=False, track_progress=True)
chart = program.plot()
chart.save("bounds.png")
print(program.res_scip)
```

Tracking retains reported primal and dual bounds in memory for the latest
solve. A solve completed in presolve may provide only one point. Plotting
requires both workers to have reported bounds. Ordinary solves still clean
up temporary logs. Debug mode writes logs in the working directory.

## Polynomial simplification

Use `program.simplify()` before `run_scip()` to collect repeated terms, remove
exact duplicate constraints, and propagate fixed-variable equalities while
retaining their equations and domains. It returns a reduction report and is
opt-in. The old `simplify_linear()` method has been removed.
See [supported simplifications and audit findings](docs/simplifications.md).

## Symbolic linear bounds

For supported linear models, `SymbolicProblem` returns exact bound formulas
in the observed probabilities. Declare which distributions are available, set
the estimand, and call `solve()`. The lower bound is a maximum of affine
expressions in those probabilities; the upper bound is a minimum.

Install the optional exact polyhedral backend (the source build requires
cddlib and GMP development headers):

```bash
python -m pip install -e '.[symbolic]'
```

Declare the available distributions without supplying numerical probabilities:

```python
from autobounds import DAG, SymbolicProblem

dag = DAG("Z -> X, X -> Y, U -> X, U -> Y", unob="U")
problem = SymbolicProblem(dag)
problem.load_data("X,Y", cond="Z")  # Every cell of P(X,Y | Z=z).
problem.set_estimand(problem.p("Y(X=1)=1") - problem.p("Y(X=0)=1"))

model = problem.write_program()  # Explicit M, c, and symbolic data labels.
bounds = problem.solve()
print(bounds.lower)  # SymPy Max of affine expressions in the data probabilities.
print(bounds.upper)  # SymPy Min of affine expressions in the data probabilities.
```

`load_data("X,Y")` declares a joint observational distribution;
`load_data("Y", do="X=0")` declares an experimental distribution. Declarations
accumulate, so observational and experimental data can be combined. Use
`add_data(problem.p("Y(X=1)=1"), label="trial")` for a single named probability.
`problem.add_assumption(problem.p("X(Z=0)=1&X(Z=1)=0"), "==", 0)` excludes IV defiers, imposing
monotonicity. Cardinalities are supplied as in `Bounder`, for example
`SymbolicProblem(dag, number_values={"Z": 3})`.

The fast linear adapter requires data and estimands to involve one
unrestricted response component. Each nonsingleton component must have a latent
parent shared by all its variables. Conditioning is supported on independent
observed roots, where conditional cells can be represented by intervention
events; these conditional distributions must exist. Nonlinear queries,
conditional ratios, and declarations spanning multiple independent components
are rejected. In particular, the adapter does not silently pool independent
latent variables. For other already-derived linear models, construct
`LinearResponseModel(matrix, target, labels=...)` directly: its model is
`q >= 0`, `sum(q) = 1`, `matrix @ q = p`, with target `target @ q`.

The exact GMP/cdd solver computes the convex hull of the response points
`(matrix[:, s], target[s])` using pycddlib's exact GMP rational arithmetic.
It removes dependent observable coordinates, converts the hull to inequalities,
and extracts both sharp endpoint envelopes. Identified targets are recovered
from their affine relation to the data. Every bound certificate is checked
exactly against all response types; the backend never falls back to floats.

The complete sharp envelopes include negative and fractional coefficients and
support signed estimands such as ATEs. `lower_certificates` and
`upper_certificates` give coefficients multiplying `(1, *model.symbols)`;
`compatibility_equalities` records data identities, and
`compatibility_inequalities` contains target-free hull inequalities. These
conditions, together with `bounds.lower <= bounds.upper`, describe the
observable compatibility region.
Sharpness assumes population data compatible with the model. Optional
`bounds.evaluate({label: probability, ...})` substitutes numerical values but
does not check compatibility. Expressions may be redundant on the compatibility
region; completeness does not imply an irredundant facet list.

The solver returns complete sharp envelopes. Hull enumeration can still be
expensive on models with many facets; a failed conversion raises an error
instead of returning a partial family labeled complete.

For the binary factorial example, combine observational and experimental data:

```python
from itertools import product

dag = DAG("A -> Y, B -> Y, U -> A, U -> B, U -> Y", unob="U")
problem = SymbolicProblem(dag)
problem.load_data("A,B,Y")
for a, b in product(range(2), repeat=2):
    problem.load_data("Y", do=f"A={a},B={b}")
problem.set_estimand(problem.p("Y(A=1)=1"))  # Y_1B, with B natural.
bounds = problem.solve()
```

This graph assumes that intervening on A does not change B. The shared latent
parent permits an unrestricted distribution over the 64 response types.
Additional observational margins are already implied by the joint distribution.
A runnable example printing the complete formulas and solve time is available
in [examples/symbolic_factorial.py](examples/symbolic_factorial.py).

## Confidence intervals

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
guide](docs/directional.md) for sampling assumptions, ties and coverage limits.

### Automatic covariate adjustment

With baseline covariates, `read_data` now defaults to `adjustment="auto"`.
It uses observed frequencies for a few groups or many well-populated
groups. For many thin groups, including typical continuous covariates,
it can select a joint multinomial logit. AutoBounds warns when it selects
regression because this assumes a correctly specified model. Check the
[selection rule and limitations](docs/discrete-adjustment.md#automatic-selection).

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

### Discrete covariate adjustment

Use baseline variables as external strata when the same causal graph applies
within each group and assumptions do not link groups.

**Check for sparse groups before interpreting confidence intervals.**
Discrete adjustment works in many settings, including the point-identified,
instrumental-variable and missing-treatment-arm examples in our benchmarks.
Reliable subsampling inference with sparse groups remains an open problem.
Even a large sample can contain very few observations for some combinations
of covariates and treatment. See [how to check sparsity](docs/discrete-adjustment.md#check-for-sparse-groups).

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
benchmarks](docs/discrete-adjustment.md) for the estimands and limitations.

### Regression adjustment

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
can extrapolate into unsupported cells. Read the [g-computation guide](docs/gcomp.md)
for the assumptions, scikit-learn interface and failure diagnostics.
The [coverage study](docs/gcomp-coverage.md) reports frequent fit failures
in small samples with sparse groups or weak overlap. Optional
[experimental pooling](docs/gcomp.md#experimental-pooling) compares
point estimates when a shared affine formula is available.

### Projection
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
[factorial example](examples/factorial_projection.py) and the
[coverage and timing comparison](docs/projection.md).

### Minimum-KL repair for subsampling

For one raw discrete sample, use
`problem.solve(ci=True, ci_method="kl_subsampling", seed=42)`.
This option screens the full sample, fits compatible probabilities by
minimum KL when needed, and uses a common cutoff for both endpoints.
See [the procedure and returned diagnostics](docs/kl-subsampling.md).

### Subsampling

A verbose run explains the default method, sampling assumptions and
coverage limitations. Use `verbose_result=False` to hide this explanation.
If any draws use relaxed assumptions or fail, AutoBounds issues one
summary `UserWarning` even in quiet mode.

For programmatic use, `result["inference"]` contains the method, settings,
assumptions, coverage note and alternative projection options. Check
`result["fallback_draws"]` and `result["unresolved_draws"]` for what happened
during the run. See the [projection guide](docs/projection.md) for the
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

## Install from source

Use a recent Python (>=3.10) and a clean virtual environment.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
python -m pip install -e .
```

This installs Autobounds in editable mode for development. For a regular install, replace the last line with:

```bash
python -m pip install .
```

## Optional features

The default install includes numerical solving, causal declarations, empirical
subsampling, and the existing SymPy-based closed-form APIs. It does not install
plotting libraries or regression/inference libraries.

| Extra | Features | Additional dependencies |
| --- | --- | --- |
| `plot` | DAG and bound plots | matplotlib, plotnine |
| `inference` | Projection, regression-based covariate models, Gaussian/KL data constraints | scipy, statsmodels, clarabel |
| `sklearn` | Cloning scikit-learn estimators and pipelines | scikit-learn |
| `symbolic` | Exact cdd hull bounds | pycddlib, with native cddlib/GMP prerequisites |

For a checkout, install the extras you need:

```bash
python -m pip install '.[plot]'
python -m pip install '.[inference]'
python -m pip install '.[plot,inference,symbolic]'
```

Use `autobounds[plot]` (and analogous combinations) when installing a published
release. Existing installations keep their already-installed dependencies;
fresh installs must request extras for these features. Missing-feature errors
include the relevant install command. Plotnine has its own statistical
dependencies, so `plot` also brings some inference libraries transitively.
The `dev` extra provides pytest and build tools; combine it with all feature
extras to run the complete suite without optional-dependency skips.

## Continuous integration

[Installed wheel tests](https://github.com/duarteguilherme/autobounds/actions/workflows/tests.yml)
build and install the package in fresh environments on Linux, macOS, and Windows
with Python 3.10 and 3.13. Separate Linux jobs test each extra alone and all
three feature extras together.
See [clean-install CI](docs/ci.md) for coverage and local reproduction commands.

## Build and publish (PyPI)

See the [release checklist](docs/releasing.md), [changelog](CHANGELOG.md), and
[0.1 migration guide](docs/migration-0.1.md) before preparing a release.

Build source and wheel distributions:

```bash
python -m pip install build twine
python -m build
```

Optional: upload to TestPyPI to verify packaging (requires an API token):

```bash
python -m twine upload -r testpypi dist/*
```

Publish to PyPI (requires a PyPI token):

```bash
python -m twine upload dist/*
```

### Direct symbolic linear equalities

`add_constraint(expression, label="t")` declares `expression = t`, where `t`
is a symbolic right-hand side. Unlike event data, the expression may be a
signed rational contrast of queries:

```python
n0 = problem.p('Y(X=1)=1') - problem.p('Y(X=0)=1')
n1 = problem.p('Y(X=0)=1')
problem.set_estimand(n0)
first = problem.solve()
problem.add_constraint(n0, label="t")
problem.set_estimand(n1)
second = problem.solve()
t = next(symbol for symbol in second.symbols if str(symbol) == "t")
sequential_lower = second.lower.subs(t, first.lower)
```

Here `problem` must use a graph containing `X,Y` and supported by the symbolic
adapter. Substitute `t` in the compatibility conditions as well as the bounds;
formulas describe feasible distributions only on that compatibility region.
A maximum of several first-stage expressions can be treated one active piece
at a time. The label is a name, not a parsed formula or a numeric right-hand
side. Substitute numeric values after solving.

This is lexicographic optimization. It certifies simultaneous minimizers only
if the second-stage minimum equals the unrestricted minimum of `n1`; it does
not generally minimize a weighted sum. Repeat with maxima for upper bounds.
The fixed-coefficient interface supports equalities with rational coefficients, not
inequalities, nonlinear constraints, or symbolic objective coefficients.
At the matrix level, `LinearResponseModel(..., constraints=[row],
constraint_labels=["t"])` provides the same functionality. Exact certificates
refer to the concatenated data and constraint rows.


### Independent response blocks

For a target that is affine in each block separately, `SymbolicProblem`
can enumerate the vertices of each response polytope. Every reported data
equation and assumption must be affine and confined to one independent block
after normalization. Use unconditional or interventional data for this path.
Root-conditional data and homogeneity declarations still use the parametric
reduction rules. The solver checks this structure automatically.

```python
from autobounds import DAG, SymbolicProblem

problem = SymbolicProblem(DAG("X -> M, M -> Y"))
for x in (0, 1):
    problem.add_data(f"M(X={x})=1", f"m{x}")
    problem.add_data(f"Y(M={x})=1", f"y{x}")
a = problem.p("M(X=0)=0&M(X=1)=1")
b = problem.p("Y(M=0)=0&Y(M=1)=1")
problem.set_estimand(a + b - 2*a*b)
bounds = problem.solve()
print(bounds.evaluate(dict(m0=.2, m1=.8, y0=.3, y1=.9)))  # (0.38, 0.48)
```

`bounds.lower` and `bounds.upper` are exact SymPy expressions on the
domain `bounds.compatibility`. The evaluator raises on incompatible data.
Each entry of `bounds.factors` lists candidate polynomials and the conditions
under which their vertices are feasible. The solver combines the ranges of
independent factors using all four endpoint products, including signed cases.
See [the binary chain example](examples/symbolic_multilinear.py).

Enumeration can grow exponentially. The multilinear backend limits the sum
of active bases considered and vertex combinations to 10,000 by default.
To change the budget, use `problem.write_program().solve(max_candidates=20000)`
after checking that `problem.solver_selection["method"]` is `"multilinear"`.
Exceeding the budget raises `UnsupportedModelError` without returning
partial bounds.

### Automatic parametric LP reduction

For models with observed independent roots and homogeneous effects across
response strata, use `SymbolicProblem(...)`; solver selection is automatic. Declare the
graph, symbolic data, `add_assumption(...)` constraints, and optionally
`add_homogeneity(...)`;
AutoBounds discovers the response features, derives a parametric LP when
possible, and eliminates nuisance coordinates symbolically. The generated
feature map, LP, and reduction report are inspectable. Unsupported
nonlinearities or unproved coefficient signs raise errors.

See [symbolic reduction details](docs/simplifications.md).

Simple supported models retain the fast linear-response solver. Models needing
reduction select the automatic reduction path before solving. Inspect
`problem.solver_selection` for the chosen method and reason. Unexpected solver
errors propagate with their traceback; they do not trigger a silent fallback.
Unsupported models raise `UnsupportedModelError` with the unsupported feature
and any applicable next step. This indicates a solver capability limit, not
infeasibility of the causal model. Invalid data and projection-budget limits
raise separate `ValueError` messages. `parametric=True` or `False` can
still force a method for debugging, but ordinary declarations need no flag.

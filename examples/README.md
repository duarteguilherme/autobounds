# Examples

## AutoBounds JASA paper

For the main applications from *An Automated Approach to Causal Inference in
Discrete Settings*, use the maintained runner:

```bash
python examples/paper_discrete.py --example all --time-limit 120
```

Run this command from the repository root after installing the package. See the
[paper example guide](../docs/paper_examples.md) for graphs, assumptions,
expected bounds, input provenance, and interpretation of unfinished solves.

## Point identification

Run `python -m examples.point_identification` for adjustment, front-door
and napkin effects. See [point identification](../docs/point_identification.md)
for support checks, assumptions and the optional numerical fallback.

## Rectangular data constraints

Run `python examples/rectangular_identification.py` from the repository root
for exact reference calculations and SCIP checks of adjustment, front-door
and napkin effects. Run `python -m examples.benchmark_formulations` for
a paired comparison of automatic selection and explicit joint equations. See the [method and its limits](../docs/rectangular.md).

## Benchmarking automatic response selection

Run `python -m examples.benchmark_response_selection` to compare the median
time to build and solve each problem with automatic selection, explicit
full enumeration and explicit marginal tables. The [selection guide](../docs/response_selection.md)
explains the size estimates and parameter budget.

## Validating marginal response tables

Run `python -m examples.validate_marginals --cases 3000 --jobs 4` to
compare both response formulations on generated models. Add `--include-auto`
to check automatic selection against both. See the
[validation report](../docs/marginal_validation.md) for diagnostic retries,
seed replay, exact checks and the cases that timed out.

## Mediation with five mediator levels

Run `python -m examples.five_level_mediation` for a binary randomized
treatment X, a five-level mediator M and a binary outcome Y. M and Y have a
shared latent cause. By default `Bounder` selects marginal response tables
and `load_data` selects rectangular data equations. The example builds
the effect from ordinary probability queries. Run with `--levels 20` for a larger problem or
`--compare-full` at five levels to compare both formulations in SCIP.

The query sums `M(X=0)=m&Y(X=1,M=m)=1` over the five mediator values and
subtracts the control risk. In full mode the parser matches shared response types
across worlds. Of the 25,600 joint response types, 5,120 satisfy the mediator condition,
12,800 satisfy the outcome condition and 2,560 satisfy both for each m.
There is no need to compare every possible pair.

Repeated calls to `problem.p(...)` reuse structural translations on the
same parser. The cache holds up to 128 expressions and 65,536 terms in
total. Larger queries still run without being stored. Each call returns
an independent query object. Data, assumptions, solver results and
feasibility checks stay outside this cache. Create a new problem if the
graph or variable cardinalities change.

The synthetic data have uniform mediator distributions in both arms and
control risk 1/4. The bounds are [−1/4, 3/4]. To see why both endpoints
are attainable, set M(1) equal to M(0) plus one modulo five. This preserves
the two observed mediator distributions. The response Y(1,M(0)) can then
be set to either constant without changing the observed Y(1,M(1)).

Check `graph.complexity({"M": 5})` before constructing the problem. The
full example has 25,602 parameters. Adding a binary parent of Y increases the
count to 26,214,404, above the default enumeration limit. The marginal compiler
checks its budget when it builds the response tables for the declared events.

## Other inference and symbolic examples

This folder keeps the current coverage and CI comparison scripts. Install the
package first (`python -m pip install -e .` from the repository root).
Commands below assume the working directory is `examples/`; from the root,
prefix script paths with `examples/`.

For a small numerical smoke run from the repository root:

```bash
python examples/iv_ate_ci_subsampling.py --n 200 --nsamples 3 --ci-workers 1
```

For exact symbolic bounds, install `.[symbolic]` and run
`python examples/symbolic_factorial.py`. The remaining scripts accept `--help`.
CLI smoke checks validate imports and argument parsing, not the statistical
properties of full Monte Carlo experiments. Large defaults can be expensive.
Historical notebooks and the Docker recipe live in [archive](../archive/README.md).

The scripts include:

## 1) Coverage with covariates (`covariate_ate_ci_coverage.py`)

Use this for coverage checks when `read_data(..., covariates=[...])` is used.

```bash
python covariate_ate_ci_coverage.py --r 20 --n 1200 --b 500 --workers 16 --ci-workers 16 --subsample-rate 0.6666667 --print-cis
```

Notes:
- uses `causalProblem` syntax (`set_ate`, `read_data`),
- CI uses subsampling via `causalProblem.solve(ci=True)` (same subsampling controls as no-covariate path).
- `--maxtime` is the per-optimization SCIP time limit in seconds.
- reports coverage for aggregate bounds and per-covariate-level (`X=x`) bounds.

## 2) Coverage without covariates (`no_covariate_ate_ci_coverage.py`)

Use this for no-covariate coverage checks via subsampling CI in `causalProblem.solve`.

```bash
python no_covariate_ate_ci_coverage.py --r 75 --n 600 --b 500 --ci-workers 16 --subsample-rate 0.6666667 --print-cis
```

Notes:
- `--maxtime` is the per-optimization SCIP time limit in seconds.

## 3) Closed-form Balke-Pearl lower-bound CI comparison (`balke_pearl_closed_form_ci_compare.py`)

Use this when you want a pure closed-form Monte Carlo comparison of:
- an oracle normal CI that knows the true active lower-bound formula,
- the current recentered subsampling rule with `gamma = 2/3` and minimum subsample size `80`,
- a standard percentile bootstrap.

```bash
python balke_pearl_closed_form_ci_compare.py --model oracle_friendly --r 500 --b 500 --workers 16
python balke_pearl_closed_form_ci_compare.py --model nearly_tied --r 500 --b 500 --workers 16
```

Notes:
- loops over `n = 100, 200, 300, 500, 1000, 2000` by default,
- uses exact population Balke-Pearl lower candidates from a binary latent IV SCM, so no solver is involved,
- `oracle_friendly` has a clearly separated active lower-bound formula,
- `nearly_tied` has a very small gap between the best two lower-bound formulas, which is useful for studying poor separability,
- default `--b` is `500`,
- writes a summary CSV plus coverage/width/active-match/point-estimate PNG plots to `examples/outputs/`.

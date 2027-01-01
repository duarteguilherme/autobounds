# Numerical bounds

Start with the [average treatment effect example](../README.md#bound-an-average-treatment-effect).
The snippets in this guide run inside the same main guard. To inspect the
underlying polynomial program and request both endpoint records, replace
the final solve in that example with the following calls.

```python
program = problem.write_program()
lower, upper, width, relative_gap = program.run_scip(verbose=False)
print(lower["dual"], upper["dual"])  # Approximately -0.3, 0.7
```

You can inspect constraints with `write_program()` before setting an estimand.
To solve, call `set_ate()` or `set_estimand()` first, then generate a fresh
program. Without observed data, the bounds reflect only the model assumptions.
If SCIP reports "infeasible or unbounded", check both the consistency of the
constraints and whether they bound the objective.

Use `problem.p("Y(X=1)=1")` for an event probability under intervention
and `problem.E("Y(X=1)")` for a mean. For example, to bound the probability
of benefit for a binary outcome, declare the joint event directly.

```python
benefit = problem.p("Y(X=1)=1 & Y(X=0)=0")
problem.set_estimand(benefit)
result = problem.solve(verbose_result=False)
```

Workers start fresh interpreters. Public interfaces and plotting/statistical
dependencies load on demand to keep numerical worker startup small, but some
startup cost remains. The `maxtime` wall-clock budget includes worker startup.

Constant tautologies are recognized exactly from their decimal tokens. False
relations are retained for SCIP to evaluate with its normal feasibility tolerance. For new single-problem
code, `Bounder` can replace `causalProblem` in this example.

## Outcomes with more than two levels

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

## Bounded continuous outcomes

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
[continuous outcomes](continuous-outcomes.md)
for assumptions, alternative methods and inference limitations.

## Before building a large model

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

## Reducing response tables for general queries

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
See [response selection](response_selection.md) for the cost model.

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
  parents, even within a district. See [overlapping latent roots](response_selection.md#overlapping-latent-roots)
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
- See [the mediation example](../examples/five_level_mediation.py) for a
  cross-world query with observational data.

## Conditional tables

Use `cond=["D"]` when each row gives a probability conditional on D.
Rows for the same cell are summed before the equations are built. If you
also observed the marginal distribution of D, supply it separately.

```python
problem = causalProblem(DAG("D -> Y"))
problem.load_data(summary=pd.DataFrame({
    "D": [1, 0, 1, 0],
    "Y": [0, 0, 1, 1],
    "prob": [0.3, 0.8, 0.7, 0.2],
}), cond=["D"])
problem.load_data(summary=pd.DataFrame({"D": [0, 1], "prob": [0.5, 0.5]}))
problem.set_ate("D", "Y")
result = problem.solve(verbose_result=False)
print(result["point lb dual"], result["point ub dual"])  # Both about 0.5
```

The example assumes the two treatment shares were measured. Leave out
the second table if the shares are unknown. Conditional equations use
a numerical lower bound on the conditioning probability. Small masses
can amplify feasibility tolerances even when the optimization gap is
small. See [conditional data and solver accuracy](architecture.md#overlapping-latent-parents-and-response-independence).

## Automatic selection of data equations

`problem.load_data(table)` uses linear block equations for complete
rectangular observational summaries and keeps the joint formulation
for other inputs. Check `problem.last_formulation` after loading a table.
Use `formulation="joint"` to request the traditional equations or
`formulation="rectangular"` to require the linear replacement.
Explicit zero cells are supported. SCIP still checks feasibility, including
when the objective simplifies to a constant. See the [selection rules,
benchmarks and examples](rectangular.md).

## Inspect solver progress

Install the [plot extra](../README.md#optional-features) and use the following inside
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
See [supported simplifications and audit findings](simplifications.md).

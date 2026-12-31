# Linear data constraints for rectangular reports

The default for numerical `Bounder.load_data` and `causalProblem.load_data`
is `formulation="auto"`. Selection happens separately for each table.
The graph can be checked before allocating any response types.

```python
from autobounds import Bounder, DAG

dag = DAG("X -> M, M -> Y, U -> X, U -> Y", unob="U")
assert dag.is_rectangular(["X", "M", "Y"])
assert not dag.is_rectangular(["X", "Y"])  # M is omitted
```

Given a complete table with columns X, M, Y and prob, use the following
inside a main guard for SCIP.

```python
problem = Bounder(dag)
problem.load_data(table)
print(problem.last_formulation)
problem.set_ate("X", "Y")
program = problem.write_program()
reduced = program.linearize().model
print(reduced.is_linear, reduced.objective)
bounds = program.run_scip(verbose=False)
```

## Choosing the formulation

| Request | Behavior |
| --- | --- |
| `"auto"` (default) | Use rectangular rows for eligible summaries. Substitute observed unconfounded root probabilities. Otherwise use joint equations. |
| `"joint"` | Build the traditional cell equations, including any products. |
| `"rectangular"` | Require rectangular rows and reject unsupported inputs. Keep root probabilities as variables with defining equations. |

Automatic replacement requires an unconditional observational summary
containing just graph variables and `prob`. The reported variables can be
a subset of the graph. Include every combination of their integer category
codes starting at zero, including explicit zero cells. The loader combines
duplicates, reads decimal probabilities as fractions, and normalizes totals
within 1e-12 of one. Strict rectangular mode rejects larger discrepancies.

Raw records, conditional tables, interventional tables, unrelated columns,
missing cells, nonrectangular projections and `optimize=False` follow the
joint path in automatic mode. The usual joint input restrictions apply.
For partial mass tables, the solver retains root variables because missing
cells can change the marginal. The joint loader still checks compatibility
through its constraints. The explicit rectangular mode is independent of
`optimize`. These choices leave the mathematical target unchanged.

Use `last_formulation` to inspect the last successful numerical table load.
A later load does not discard earlier equations. A mixed program can contain
both kinds of rows. Solver linearization remains opt-in. The separate
`linearize()` call in the example inspects a reduced copy of the program.

## Graphical condition

A response block here is a district, the transitive closure of sharing
latent parents. Consider unrestricted deterministic response functions,
with independent distributions across blocks. For each reported node,
trace its observed-variable parents backward, stopping on each path as soon
as a reported parent is reached. Every omitted variable visited on the way
must be in the reported node's block.

To see sufficiency, fix the report. Each visited subgraph can be evaluated
using the reported inputs and one response block. Intersecting the required
sets of types within each block gives a Cartesian product across blocks.

For necessity on the unrestricted type space, take a path from an omitted
ancestor in another block to a reported node with no intervening reported
variable. At the last block crossing, choose the upstream variable to be
constant zero in one tuple of functions and constant one in a second tuple.
Let the first downstream function copy that bit in the first tuple and
invert it in the second. Copy the result along the remaining path, ignoring
all other inputs. Set all other reported variables to constants. Both tuples
give the same report, but exchanging the downstream block changes the
reported endpoint. The cell therefore fails the Cartesian product test.
This criterion concerns fixed projections. It does not classify arbitrary
pooling, selection rules or models with further restrictions on response types.

## Turning the table into equations

Walk the reported variables in topological order. At a positive prefix h,
let S be the current set of compatible types in the block that determines
the next answer. If the current block mass is m, the mass for child a is
m times P(h,a)/P(h). Only that block changes. The loader sets the sum of
the child type probabilities equal to this value. It omits one sibling
whose mass follows from normalization, skips descendants of a zero prefix,
and preserves conflicting required masses for feasibility testing. This
replaces products in the data without changing the objective or removing
other assumptions.

When two response vectors A and B inside a district are independent and
the data fix P(E(A)) to p, the solver can also use
P(E(A), B=b) = p P(B=b). The implementation looks for disjoint sums of
known response events to establish p. It retains the original independence
constraints even if no such cover is found. As with the existing joint
loader, these independence restrictions may only be necessary conditions
for a general overlapping-latent graph.

## What the examples establish

Run `python examples/rectangular_identification.py`. The script checks
three synthetic laws against separate calculations from the observed tables.

| Design | Reference ATE | Reduced program |
| --- | ---: | --- |
| Adjustment by W | 1/5 | Linear |
| Front-door through M | 6/25 | Linear |
| Napkin with two latent causes | 3/10 | Nonlinear independence constraints remain |

For front-door, average P(Y=1 given m,t) over natural treatment values t
using P(t), then average over m using P(m given x).

For the [napkin graph](https://www.statslab.cam.ac.uk/~qz280/teaching/causal-2026/notes/lecture-10.html),
use W → Z → X → Y with one latent parent shared by W and X and another
shared by W and Y. Define K(x,y,z) as the sum over w of
P(w) P(x,y given w,z). This is the joint law of X and Y after setting Z.
Because X(z) and Y(x) are independent, K(x,1,z) divided by the sum of
K(x,y,z) over y recovers the risk under x whenever the denominator is
positive and the required conditioning cells have support. Both z values
agree in this fixture. Using one common latent instead changes the model
and yields the interval [−0.085, 0.515] on the same data.

Rectangularity alone does not establish point identification. The script
checks that the reduced objective is an exact constant on the feasible
set and solves the original program in both directions. A constant
objective still requires a compatible model. The examples have generating
laws by construction. For arbitrary inputs, check feasibility and solver
status before reporting a point. Matching numerical estimates alone do
not prove an identity.


## Reproducing the timing comparison

Run `python -m examples.benchmark_formulations --repeats 5 --seconds 1`
from the checkout. The script alternates order and reports median elapsed
milliseconds for setup plus both native SCIP solves, with a separate time
limit per endpoint. It excludes process startup, result polling and file
I/O. It checks both primal and dual values of completed endpoints against
the expected bounds. A timeout counts as unfinished.

| Design | Joint median ms | Auto median ms | Joint optimal | Auto optimal |
| --- | ---: | ---: | ---: | ---: |
| Adjustment | 2027.58 | 10.75 | 0/10 | 10/10 |
| Front-door | 2016.86 | 9.39 | 0/10 | 10/10 |
| Napkin | 2023.94 | 20.12 | 0/10 | 10/10 |
| Confounded treatment | 7.14 | 4.85 | 10/10 | 10/10 |
| No overlap | 7.85 | 4.36 | 10/10 | 10/10 |
| Omitted mediator | 23.36 | 23.50 | 10/10 | 10/10 |

These are local measurements on small examples with Python 3.13.5,
PySCIPOpt 6.0.0 and SCIP 10.0.0. The first three joint
medians reflect the time limit. The omitted-mediator case uses joint
equations in both runs. Timings vary by machine, solver version and load.
The selection rule uses graph and table structure. It does not solve both
formulations at runtime or guarantee a speedup for every problem.

The public `run_scip()` path launches two worker processes. A separate
single run of the six examples with automatic selection took about 0.6 to
1.0 seconds each including startup. Both bounds matched their references.

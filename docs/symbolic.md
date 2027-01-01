# Symbolic bounds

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
in [examples/symbolic_factorial.py](../examples/symbolic_factorial.py).

## Direct symbolic linear equalities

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


## Independent response blocks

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
See [the binary chain example](../examples/symbolic_multilinear.py).

Enumeration can grow exponentially. The multilinear backend limits the sum
of active bases considered and vertex combinations to 10,000 by default.
To change the budget, use `problem.write_program().solve(max_candidates=20000)`
after checking that `problem.solver_selection["method"]` is `"multilinear"`.
Exceeding the budget raises `UnsupportedModelError` without returning
partial bounds.

## Automatic parametric LP reduction

For models with observed independent roots and homogeneous effects across
response strata, use `SymbolicProblem(...)`; solver selection is automatic. Declare the
graph, symbolic data, `add_assumption(...)` constraints, and optionally
`add_homogeneity(...)`;
AutoBounds discovers the response features, derives a parametric LP when
possible, and eliminates nuisance coordinates symbolically. The generated
feature map, LP, and reduction report are inspectable. Unsupported
nonlinearities or unproved coefficient signs raise errors.

See [symbolic reduction details](simplifications.md).

Simple supported models retain the fast linear-response solver. Models needing
reduction select the automatic reduction path before solving. Inspect
`problem.solver_selection` for the chosen method and reason. Unexpected solver
errors propagate with their traceback; they do not trigger a silent fallback.
Unsupported models raise `UnsupportedModelError` with the unsupported feature
and any applicable next step. This indicates a solver capability limit, not
infeasibility of the causal model. Invalid data and projection-budget limits
raise separate `ValueError` messages. `parametric=True` or `False` can
still force a method for debugging, but ordinary declarations need no flag.

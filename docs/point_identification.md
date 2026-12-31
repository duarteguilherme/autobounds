# Checking point identification

Use `identify_ate` for an observational population table. The target is the
probability of outcome level 1 under treatment level 1 minus that under
level 0. For a problem with additional assumptions or other estimands,
call `Bounder.identify()` on the problem that contains those declarations.

## Graphical shortcuts

```python
from autobounds import DAG, identify_ate
from fractions import Fraction
import pandas as pd

graph = DAG("W -> X, W -> Y, X -> Y")
table = pd.DataFrame({
    "W": [0, 0, 0, 0, 1, 1, 1, 1],
    "X": [0, 0, 1, 1, 0, 0, 1, 1],
    "Y": [0, 1, 0, 1, 0, 1, 0, 1],
    "prob": [Fraction(p, 100) for p in (36, 4, 7, 3, 5, 5, 12, 28)],
})
formula = identify_ate(graph, "X", "Y")
print(formula.formula)
result = identify_ate(graph, "X", "Y", table)
assert result.status == "identified" and result.exact
assert result.risks == (Fraction(3, 10), Fraction(1, 2))
assert result.value == Fraction(1, 5)
print(result.support_variables, result.support)
```

The unadjusted risk difference is 0.44. Averaging the two treatment-specific
risks over W gives 0.50 and 0.30, hence an effect of 0.20. The support keys
give levels of `support_variables` in order. In this example each of the
four (X, W) cells has positive mass.

Supply a DataFrame with every observed variable and a `prob` column. Each
joint cell must appear once, including zeros. Levels start at zero. Declare
nonbinary covariates or mediators with `number_values={"W": 5}`. Treatment
and outcome must be binary. The probabilities must be nonnegative and sum
to one exactly. Float inputs use their decimal representations and produce
`exact=False`. Use fractions for population laws. Sampling error can break
exact factorization, so an empirical table may require a separate inference
workflow.

* On fully observed DAGs, the method checks the product of local conditional
  probabilities against the complete joint law. It adjusts for the observed
  parents of treatment. A stratum of zero mass contributes nothing. Both
  arms must occur in every positive stratum. If there is no directed path
  from treatment to outcome, both risks equal the observational risk.
* For the three-node front-door graph X → M → Y with a hidden common cause
  of X and Y and no hidden parent of M, the method averages the outcome
  kernel over natural treatment and then averages over M under each arm.
  Every observed mediator level needs support under both arms. This model
  can generate any joint table by drawing natural X and the vector of
  Y responses together and drawing mediator responses independently.
* These graphical evaluations skip the response parser and SCIP. Other
  latent graphs with data proceed to the algebraic route. The available
  rules cover a subset of identifiable effects. A failure to derive a
  formula leaves identification open.

## Algebraic shortcut and feasibility

```python
from autobounds import Bounder

problem = Bounder(graph)
problem.load_data(table)
problem.set_ate("X", "Y")
assert problem.identify().value == Fraction(1, 5)
problem.add_assumption(problem.p("Y(X=1)=1"), "==", 0)
assert problem.identify().status == "infeasible"
```

The algebraic route first tests whether the linear equalities fix the
objective by exact row reduction. If this is inconclusive, it tries the
existing iterative algebraic reductions on the compiled model. A constant
objective establishes the same value for every feasible response law.
It still needs a feasible law. The checker first tries zero for the remaining
variables. Otherwise it makes one SCIP feasibility solve and attempts to
recover rational coordinates from the solution. It reconstructs eliminated
variables and checks domains, equations, inequalities and the objective
against the original compiled model using rational arithmetic. The
`steps` field records the reductions. Exactness here concerns the compiled
coefficients, including any rounding already present in the declarations.

The napkin example uses this route to certify 3/10. The conclusion is
relative to the response independence constraints implemented in AutoBounds.
See [overlapping latent roots](response_selection.md#overlapping-latent-roots).
Run `python -m examples.point_identification` to reproduce all three results.

## Interpreting the result

| Status | Interpretation |
|---|---|
| `formula` | Graphical expression only. Data and compatibility remain unchecked. |
| `identified` | The target has a value under the stated assumptions. |
| `unsupported` | A required conditioning event has zero probability. See `reason`. |
| `infeasible` | A contradiction was detected. The compatibility field distinguishes exact contradictions from numerical SCIP infeasibility. |
| `unresolved` | The shortcut could not establish uniqueness and feasibility. |

Only `identified` carries a value. A time limit without a verified witness
leaves the answer unresolved. The rational reconstruction can also fail on
a feasible model. Numerical convergence alone never triggers identification.

Pass `fallback="bounds"` to request ordinary numerical bounds on the original
model if identification is inconclusive or treatment support fails. Inspect
`result.bounds.lower` and `result.bounds.upper` when available. Use a main
guard in scripts because this fallback starts solver workers. The optional
`maxtime` applies to each solver invocation. Existing `solve()` and
`run_scip()` behavior is unchanged.

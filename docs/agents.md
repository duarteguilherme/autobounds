# Using AutoBounds with a research agent

Give the agent the [analysis skill](../skills/autobounds/SKILL.md) and
the research question. The skill folder includes two runnable examples
that require the current AutoBounds package. A repository checkout can
be used directly by pointing a client at the file. For an installed
Codex skill, copy the entire `skills/autobounds` directory to the client's
skills directory.

## Numerical analysis

Supply the population, contrast, variable coding, graph assumptions and
which probabilities are joint, conditional or interventional. Ask the agent
to distinguish proposed restrictions from those you specified. Save the
construction script along with the report. The following example uses the
population risk difference under hidden confounding.

```python
import json
import pandas as pd
from autobounds import Bounder, DAG
from autobounds.reporting import complexity_report, solve_report


def main():
    graph = DAG("X -> Y, U -> X, U -> Y", unob="U")
    print(complexity_report(graph))
    problem = Bounder(graph)
    problem.load_data(pd.DataFrame({
        "X": [0, 0, 1, 1], "Y": [0, 1, 0, 1],
        "prob": [.3, .2, .1, .4],
    }))
    problem.set_ate("X", "Y")
    record = solve_report(
        problem, target="Population P(Y(1)=1) - P(Y(0)=1)",
        assumptions=["U is a hidden common cause of X and Y"],
        inputs=[__file__], maxtime=30, tolerance=1e-5,
    )
    print(json.dumps(record, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
```

The outer interval is approximately [−0.3, 0.7]. The numerical skill example
adds the restriction that treatment cannot decrease the outcome for any
individual. Its interval becomes [0, 0.7]. The restriction is a separate
substantive choice.

`solve_report` reads the specified local files to compute SHA-256 digests.
Pass the actual input paths, including the script for embedded data. The
report contains basenames and digests, graph, cardinalities, response plan,
target, assumptions, imported version, backend, solver settings, elapsed
seconds and endpoint diagnostics. The caller supplies the descriptive text
and file references. The function cannot infer whether they match the
declared constraints. Treat these annotations and filenames as potentially
sensitive. The report omits raw data and solver witnesses.

For a previously solved program use `program.last_result.report(tolerance=1e-5)`.
This does not repeat the solve. The result uses null for unavailable values.

| Status | Interpretation |
|---|---|
| `converged` | Two finite primal and dual pairs agree within the recorded absolute tolerance. |
| `unfinished` | Inspect the remaining gaps. Only a pair of finite, ordered duals supplies an outer interval. |
| `infeasible` | Both workers reported a contradiction. Review the assumptions and data jointly. |
| `inconsistent` | Conflicting statuses or bounds require investigation. The interval is withheld. |
| `unbounded`, `infeasible_or_unbounded` | Check the objective and feasible set separately. |
| `unsupported`, `invalid_input`, `budget_exceeded`, `missing_dependency` | Inspect the operation and suggested recovery. |

For a failure before solving, call `error_report(exc, operation="construct")`
from `autobounds.reporting` on a caught exception. Unexpected runtime errors
propagate. A `SymbolicBounds` result offers `.report()` with text expressions,
certificates and compatibility conditions. Check those conditions before
evaluation. A numerical interval of zero width alone does not prove point
identification. See [exact checks](point_identification.md).

## Validation

Run `python -m pytest -q tests/test_agent_reporting.py` for deterministic
checks and see the [agent evaluation](../evals/agent/README.md) for the
12 cases, human review protocol and replayable IV pilot.

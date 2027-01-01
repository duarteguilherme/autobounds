# AutoBounds

AutoBounds computes bounds on causal effects from a causal graph, data and
assumptions. Use it when several causal explanations fit the same observations
and you want to know which effects are still possible.

[Examples](https://github.com/duarteguilherme/autobounds/blob/main/examples/README.md) · [Numerical bounds](https://github.com/duarteguilherme/autobounds/blob/main/docs/numerical.md) ·
[Confidence intervals](https://github.com/duarteguilherme/autobounds/blob/main/docs/inference.md) · [Symbolic bounds](https://github.com/duarteguilherme/autobounds/blob/main/docs/symbolic.md) ·
[Migration to 1.0](https://github.com/duarteguilherme/autobounds/blob/main/docs/migration-0.1.md)

## Installation

AutoBounds requires Python 3.10 or newer. To install the published release, run

```bash
python -m pip install autobounds
```

To use the code in this checkout, run the following from the repository root.

```bash
python -m pip install -e .
```

The base installation includes PySCIPOpt for numerical bounds and supports
empirical subsampling. See [optional features](#optional-features) for exact
symbolic formulas, regression, projection and plotting.

## Bound an average treatment effect

Suppose treatment X and outcome Y are binary. An unobserved variable U
affects both, so the observed difference in means may reflect confounding.
The four rows below give the joint probabilities of X and Y.

Save this as `example.py` and run `python example.py`. The main guard lets
SCIP workers start safely in separate processes.

```python
import pandas as pd
from autobounds import DAG, causalProblem


def main():
    graph = DAG("X -> Y, U -> X, U -> Y", unob="U")
    problem = causalProblem(graph)
    table = pd.DataFrame({
        "X": [0, 0, 1, 1],
        "Y": [0, 1, 0, 1],
        "prob": [0.3, 0.2, 0.1, 0.4],
    })
    problem.load_data(summary=table)
    problem.set_ate("X", "Y")
    result = problem.solve(verbose_result=False)
    print(result["point lb dual"], result["point ub dual"])


if __name__ == "__main__":
    main()
```

The bounds are approximately **[−0.3, 0.7]**. The observed difference is
0.4, yet the causal effect could be negative, zero or positive. The bounds
treat the table as fixed. Sampling uncertainty requires a separate calculation.

## Work with individual observations

For a data frame `rows` with one observation per row, start a fresh problem
inside `main()` using the same graph.

```python
problem = causalProblem(graph)
problem.read_data(raw=rows)
problem.set_ate("X", "Y")
result = problem.solve(ci=True, seed=42)
print(result["ci method"])
print(result["2.5% lb bounds"], result["97.5% ub bounds"])
```

For an unadjusted discrete model, the automatic method tries Fang–Santos
directional inference when it can verify an eligible symbolic formula.
Otherwise it uses corrected subsampling. Inspect `result["inference"]` for
assumptions and diagnostics. Neither method guarantees uniform coverage.
The [inference guide](https://github.com/duarteguilherme/autobounds/blob/main/docs/inference.md) explains method selection,
failed draws and [projection alternatives](https://github.com/duarteguilherme/autobounds/blob/main/docs/projection.md).

## Choose a workflow

| Goal | Where to start |
|---|---|
| Compute numerical bounds for a custom effect | Use [`p()`, `E()` and `set_estimand()`](https://github.com/duarteguilherme/autobounds/blob/main/docs/numerical.md) with `causalProblem` or `Bounder`. |
| Check whether the data identify an effect | See [point identification](https://github.com/duarteguilherme/autobounds/blob/main/docs/point_identification.md) for `identify_ate` and `problem.identify()`. |
| Derive formulas in observed probabilities | Declare a [`SymbolicProblem`](https://github.com/duarteguilherme/autobounds/blob/main/docs/symbolic.md). |
| Adjust for baseline covariates | Pass `covariates` to `read_data`. Review [observed strata](https://github.com/duarteguilherme/autobounds/blob/main/docs/discrete-adjustment.md) and [regression assumptions](https://github.com/duarteguilherme/autobounds/blob/main/docs/gcomp.md). |
| Analyze an outcome with more than two levels | Choose [category scores](https://github.com/duarteguilherme/autobounds/blob/main/docs/numerical.md#outcomes-with-more-than-two-levels) or declare a [bounded continuous outcome](https://github.com/duarteguilherme/autobounds/blob/main/docs/continuous-outcomes.md). |
| Combine experiments and observational data | Follow the [factorial projection example](https://github.com/duarteguilherme/autobounds/blob/main/examples/factorial_projection.py). |
| Estimate the size of a mediation model | Check [response table selection](https://github.com/duarteguilherme/autobounds/blob/main/docs/response_selection.md) and the [five-level mediator example](https://github.com/duarteguilherme/autobounds/blob/main/examples/five_level_mediation.py). |
| Reproduce published analyses | Run the [JASA paper examples](https://github.com/duarteguilherme/autobounds/blob/main/docs/paper_examples.md). |
| Automate analysis with an AI agent | Use the [AutoBounds skill](https://github.com/duarteguilherme/autobounds/blob/main/skills/autobounds/SKILL.md), [JSON reporting guide](https://github.com/duarteguilherme/autobounds/blob/main/docs/agents.md) and [evaluation tasks](https://github.com/duarteguilherme/autobounds/blob/main/evals/agent/README.md). |

## Optional features

Choose the features you need. For a source checkout, replace
`autobounds` with `.` in the commands below.

| Command | Adds |
|---|---|
| `python -m pip install 'autobounds[symbolic]'` | Exact polyhedral calculations with pycddlib. Building from source may require cddlib and GMP development headers. |
| `python -m pip install 'autobounds[inference]'` | Projection and regression with SciPy, statsmodels and Clarabel. |
| `python -m pip install 'autobounds[sklearn]'` | Support for scikit-learn estimators and pipelines. |
| `python -m pip install 'autobounds[plot]'` | Graph and bound plots with matplotlib and plotnine. |

## Development

```bash
python -m pip install -e '.[dev,plot,inference,symbolic,sklearn]'
python -m pytest
```

See the [architecture](https://github.com/duarteguilherme/autobounds/blob/main/docs/architecture.md), [clean wheel tests](https://github.com/duarteguilherme/autobounds/blob/main/docs/ci.md),
[release checklist](https://github.com/duarteguilherme/autobounds/blob/main/docs/releasing.md) and [changelog](https://github.com/duarteguilherme/autobounds/blob/main/CHANGELOG.md).
The [archive](https://github.com/duarteguilherme/autobounds/blob/main/archive/README.md) preserves historical notebooks and setup instructions.

## Credits

AutoBounds is an ongoing collaborative research and software development
enterprise led by Kai Cooper, Guilherme Duarte, Dean Knox, and Jonathan Mummolo.
It was originally developed by Guilherme Duarte, Dean Knox, Jonathan Mummolo,
Ilya Shpitser, and Noam Finkelstein (see [*An Automated Approach to Causal
Inference in Discrete Settings*](https://doi.org/10.1080/01621459.2023.2216909),
JASA, 2024). Guilherme Duarte serves as the creator and maintainer of the R
package. Additional contributions have been made by Lisa Schulze-Bergkamen
and Jeremy Zucker.

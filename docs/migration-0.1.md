# Migrating to 1.0

## Installation

Python 3.10 or newer is required. CI exercises Python 3.10 and 3.13 on Linux,
macOS, and Windows. Other Python versions are not covered by that matrix.

The base package provides numerical SCIP solving and empirical subsampling.
Request `autobounds[plot]` for plotting, `autobounds[inference]` for Gaussian/KL
and regression-based inference, or `autobounds[symbolic]` for exact linear
symbolic bounds. Combine extras as `autobounds[plot,inference,symbolic]`.
The symbolic extra may require native cddlib/GMP development libraries to build.
Existing environments retain previously installed dependencies; test a fresh
environment when checking whether your application declares all its extras.

## Moving from the archived notebooks

Use the [maintained paper examples](paper_examples.md) for current scripts.
For a single numerical problem, these calls work on `Bounder` and on the
default bounder of `causalProblem`.

| Historical operation | Current call |
| --- | --- |
| Signed event probability | `problem.p("Y(X=1)=1", sign=-1)` or `problem.query("Y(X=1)=1", -1)` |
| Conditional probability | `problem.p("Y=1", cond="X=1")` |
| Conditional mean of a numerically coded outcome | `problem.E("Y", cond="X=1")` |
| Display graph | `dag.plot()` or `problem.plot_graph()` with the plot extra |
| Export numerical program | `problem.to_pip("model.pip", sense="min")` after declaring the estimand |

The second positional argument of `query` is the sign. The second positional
argument of `p` is the conditioning event. Supply conditioning separately
from the event and use explicit equalities joined by `&`. For instance,
write `D(Z=1)=1 & D(Z=0)=0` for a binary increase.

For multivalued outcomes, the conditional mean now conditions every term.
Earlier results could mix conditional and marginal probabilities. Rerun
affected analyses, including those using a negative conditional sign.

## Multivalued ATEs

Earlier versions of `set_ate("D", "Y")` compared the probability of Y = 1
even when Y had more than two levels. For a discrete outcome the default
now compares means using all declared category codes. Binary results
are unchanged. Review earlier multivalued analyses to choose the intended
scale. Use `outcome_values=[0, 10, 50, 100]` for four categories with those
scores, or `outcome_values=[0, 1, 0, 0]` to retain the old four-category
contrast. For any number of categories the old contrast can also be written
as an explicit query on a fresh model.

```python
problem.set_estimand(problem.p("Y(D=1)=1") - problem.p("Y(D=0)=1"))
```

## Script entry points

SCIP solving now starts workers using multiprocessing's spawn mechanism.
Put script execution behind a main guard so workers can import the module
without recursively starting more solves:

```python
def main():
    # Construct your problem and invoke its solver here.
    ...


if __name__ == "__main__":
    main()
```

Native SCIP model objects stay inside their worker processes. Legacy inspection
models do not represent the solved worker state; use returned solver results.

## Retired APIs and simplification

The following historical calls raise `NotImplementedError` with migration
guidance. The working shortcuts above remain available.

| Retired or unimplemented call | Supported approach |
|---|---|
| `Program.run_couenne`, `Program.run_pyomo` | `Program.run_scip()` |
| `Program.to_obj_pyomo`, `Program.to_cip` | `Program.to_pip()` exports a polynomial program |
| `utils.parse_estimand` | Construct queries with `p()` and call `set_estimand()` |
| `utils.introduce_prob_into_progr` | `load_data()` for tables or `read_data()` for rows |
| `canonicalModel.find_index` | `get_functions()` for compatible response functions |
| `closedProblem.get_subtraction_bounds` | Express the contrast in `SymbolicProblem` when supported |

The old `simplify_linear` method has been removed.
`Program.simplify()` performs conservative polynomial simplification.

Compilation automatically removes variables that constraints prove are zero.
This includes individual-level restrictions expressed as zero probabilities
when the polynomial representation establishes that each affected term is
nonnegative. An ambiguous product such as `x*y = 0` does not by itself justify
removing either variable. Population contrasts are not automatically treated
as individual-level exclusions.

Use `Program.compile(eliminate_zeros=False)` to inspect the unreduced model.
Successful generated distributions reconstruct eliminated variables as zero.
Explicit user exclusions and other mutating operations are separate from this
compilation pass.

## Imports and versions

Public package imports remain available and load on demand. Both historical
`autobounds.Bounder` and `autobounds.bounder` import paths remain supported.
`autobounds.__version__` now includes prerelease suffixes and matches installed
distribution metadata. `version_info` and the human-readable `version` remain
available. Version 1.0.0 uses `releaselevel="final"` and `serial=0`.

The symbolic backend handles supported linear response models. It is not a
general nonlinear quantifier-elimination solver.

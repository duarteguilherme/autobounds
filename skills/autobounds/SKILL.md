---
name: autobounds
description: Specify, compute, check and explain discrete causal effects or partial identification bounds in the AutoBounds Python package. Use for research analyses, sensitivity scenarios and replay of solver results.
---

# AutoBounds research analysis

## Before computing

Record the population, observed and latent nodes, causal arrows, domain sizes,
outcome scale, intervention levels and contrast direction. Separate assumptions
given by the researcher from suggestions. Ask about ambiguous coding if it
changes the sign or meaning. Keep a fresh model for each scenario and state
which edge or restriction changed relative to the specified baseline.

Check probability units, missing cells and conditioning. A partial joint
table can sum to less than one. Preserve rounded data unless authorized to
change it. For P(X,Y | R=1) supply the R column and `cond=["R"]`. For
P(X,Y,R=1) supply the joint rows directly. Never treat conditioning as an
intervention. Do not silently assume overlap, monotonicity, exclusion or
independent latent causes.

## Choose the calculation

* Use `dag.complexity(number_values)` before constructing a numerical model.
  For strict JSON, use `autobounds.reporting.complexity_report(dag, number_values)`
  which converts tuple keys to lists of nodes. Report costly components.
  The counts are for full enumeration. Keep
  automatic response selection and the parameter budget unless the task
  requires another formulation. Preserve graph edges and cardinalities.
* For a binary population risk difference with a complete observational
  table, `identify_ate(dag, "X", "Y", data)` can skip enumeration. With
  additional assumptions, use `Bounder.identify()` on the declared problem.
  Only `identified` carries a value. Report support failures.
* Use `Bounder` for one numerical model, `causalProblem` for orchestration
  or inference, and `SymbolicProblem` for supported symbolic models.
  `p.set_ate("X", "Y")` targets the difference in risks of Y=1 under
  X=1 versus X=0. For a numeric mean use `p.E("Y", cond="X=1")` with the
  actual cardinality. For a subgroup effect include the same membership
  event in both joint numerator terms and divide by its probability with
  `set_estimand(numerator, div=denominator)`. Disclose the denominator
  floor `p.safe_min` and check whether the subgroup can have zero mass.
* To rule out a response event, use `p.set_p_to_zero(p.p(event))`.
  Record the event before solving. Use a main guard for SCIP subprocesses.

## Check the answer

Use the [runnable example](scripts/adjustment.py) for a complete table.
It adjusts for a common cause W and computes the difference in risks.
The [numerical example](scripts/response_bounds.py) shows a latent cause,
a joint response restriction using `&`, and `autobounds.reporting.solve_report`.
That helper records the graph, settings, checksums and endpoint diagnostics.
Its target and assumptions arguments document decisions. Declare them on
the model itself before calling it. Pass source paths in `inputs` and keep
the construction script. Record `autobounds.__version__` from the imported
package when running from a checkout.

To inspect a numerical solve directly, call `program = p.write_program()`, then
`program.run_scip(verbose=False, maxtime=60, theta=-1)` and inspect
`program.last_result.report(tolerance=1e-5)`. The theta option controls
interval width, not endpoint accuracy.

Check both primal and dual values at each endpoint. Report an unfinished
outer interval only from finite lower and upper duals. Never label it sharp.
Missing endpoints alone cannot establish infeasibility. No interval exists for an infeasible model. Report the joint conflict and
avoid attributing it to one assumption without a comparison. Distinguish
unbounded, ambiguous, unsupported and interrupted results. Check compatibility
before evaluating symbolic expressions. Numerical agreement alone cannot
certify exact identification. Distinguish identification bounds from sampling
uncertainty.

Return the conclusion and assumptions, the estimand, a runnable script and
a strict JSON record with input references and checksums, versions, settings,
runtime and endpoints. Keep sensitive data local. Use separate files for
scenarios so another researcher can reproduce each change.

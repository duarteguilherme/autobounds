"""Opt-in, JSON-safe research records for declared numerical problems."""
import json
from hashlib import sha256
from importlib import import_module
from math import isfinite
from pathlib import Path
from time import perf_counter

from ._version import __version__
from .exceptions import UnsupportedModelError


def error_report(exc, *, operation):
    """Classify expected failures without embedding input data or tracebacks."""
    message = str(exc)
    if isinstance(exc, UnsupportedModelError):
        status = "unsupported"
        action = "Review the method's supported graphs, queries and data regimes."
    elif isinstance(exc, ImportError):
        status = "missing_dependency"
        action = "Check the installed backend and optional dependencies."
    elif isinstance(exc, ValueError) and (
            ("exceed" in message and "max_parameters" in message)
            or "requires more than 2**4096 response functions" in message):
        status = "budget_exceeded"
        action = "Inspect dag.complexity and the requested response scopes."
    elif isinstance(exc, ValueError):
        status = "invalid_input"
        action = "Check levels, data regimes, probabilities and the target."
    elif isinstance(exc, RuntimeError) and "SCIP reported infeasible or unbounded" in message:
        status = "infeasible_or_unbounded"
        action = "Check feasibility separately and inspect objective domains."
    elif isinstance(exc, RuntimeError) and "SCIP reported an unbounded objective" in message:
        status = "unbounded"
        action = "Inspect the objective, its denominator and variable domains."
    else:
        raise exc
    return dict(status=status, operation=operation, next_step=action, outer=None)


def input_reference(path):
    """Identify a local input by basename and digest without exporting records."""
    path = Path(path)
    digest = sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(65536), b""):
            digest.update(chunk)
    return {"name": path.name, "sha256": digest.hexdigest()}


def solve_report(problem, *, target, assumptions, inputs=(), maxtime=60,
                 tolerance=1e-5, limits=(None, None)):
    """Solve a Bounder and return a strict JSON-compatible numerical report.

    The caller describes the target, assumptions and source files. These
    annotations do not add constraints. Keep the construction script for replay.
    """
    if not isinstance(target, str) or not target.strip():
        raise ValueError("Provide the target and its direction")
    if not isinstance(assumptions, (list, tuple)) or not all(
            isinstance(a, str) and a.strip() for a in assumptions):
        raise ValueError("Provide assumptions as a list of strings")
    if (isinstance(maxtime, bool) or not isfinite(maxtime) or maxtime <= 0
            or isinstance(tolerance, bool) or not isfinite(tolerance) or tolerance < 0):
        raise ValueError("Use a positive time limit and a finite nonnegative tolerance")
    if len(limits) != 2 or any(x is not None and not isfinite(x) for x in limits):
        raise ValueError("Provide two finite limits or None for open endpoints")
    if isinstance(inputs, (str, Path)):
        raise ValueError("Provide inputs as a sequence of paths")
    record = dict(
        schema_version=1, autobounds=__version__, backend="SCIP", target=target,
        assumptions=list(assumptions), inputs=[input_reference(path) for path in inputs],
        graph=dict(edges=[list(e) for e in sorted(problem.dag.E)],
                   latent=sorted(problem.dag.U),
                   cardinalities={k: int(v) for k, v in problem.number_values.items()}),
        settings=dict(maxtime=float(maxtime), tolerance=float(tolerance), theta=-1,
                      limits=[None if x is None else float(x) for x in limits],
                      safe_min=float(problem.safe_min)),
    )
    start = perf_counter()
    operation = "compile"
    try:
        program = problem.write_program()
        record["response_plan"] = problem.last_response_plan
        operation = "load_backend"
        # Detect missing bindings before a worker wraps the import error.
        record["pyscipopt"] = import_module("pyscipopt").__version__
        operation = "solve"
        program.run_scip(verbose=False, theta=-1, maxtime=maxtime, limits=limits)
    except (ValueError, ImportError, RuntimeError) as exc:
        record.update(error_report(exc, operation=operation))
    else:
        record.update(program.last_result.report(tolerance=tolerance))
    record["elapsed_seconds"] = perf_counter() - start
    json.dumps(record, allow_nan=False)
    return record


def complexity_report(dag, number_values=None):
    """Inspect full response counts with a JSON array of named components."""
    counts = dag.complexity(number_values)
    return {**counts, "components": [
        {"nodes": list(nodes), "parameters": size}
        for nodes, size in sorted(counts["components"].items())
    ]}

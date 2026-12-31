"""Weaken explicit declarations only on proven infeasible subsamples."""
from copy import deepcopy
from dataclasses import replace
from math import isfinite, nan
from time import monotonic

from ..backends.scip import ScipBackend

DECLARATIONS = {"add_assumption", "add_constraint", "set_p_to_zero"}


def usable(result):
    lower, upper = (result[f"point {side} dual"] for side in ("lb", "ub"))
    return isfinite(lower) and isfinite(upper) and lower <= upper + 1e-7


def _compile(bounder, declarations, limits):
    """Reintroduce declarations after the protected data and graph operations."""
    owners = {}
    for number, step in enumerate(deepcopy(declarations), 1):
        start = len(bounder.constraints)
        zeros = bounder.zero_parameters.copy()
        getattr(bounder, step["method"])(*step["args"], **step["kwargs"])
        # set_p_to_zero already emitted explicit equations. Keep the variables
        # so removing that group restores its response types and normalization.
        bounder.zero_parameters = zeros
        for index in range(start, len(bounder.constraints)):
            owners[f"row_{index}"] = number
    program = bounder.write_program(preserve_rows=True)
    model = program.compile(limits, eliminate_zeros=False)
    if len(model.constraints) != len(program.constraints):
        raise RuntimeError("Cannot trace IIS rows through compilation")
    return model, owners


def retry_bounds(bounder, declarations, limits, maxtime, report):
    """Recheck feasibility before removal. A timeout is never an IIS."""
    failed = {f"point {side} {kind}": nan for side in ("lb", "ub")
              for kind in ("dual", "primal")}
    deadline = monotonic() + maxtime if maxtime is not None else None
    model, owners = _compile(bounder, declarations, limits)
    dropped = report["dropped"]
    report["status"] = "unresolved"
    while True:
        rows = {f"row_{i}": row for i, row in enumerate(model.constraints)
                if owners.get(f"row_{i}") not in dropped}
        active = replace(model, constraints=tuple(rows.values()))
        result = {}
        for side, sense in (("lb", "minimize"), ("ub", "maximize")):
            solver = ScipBackend.build_model(active, sense, row_names=list(rows))
            solver.hideOutput()
            if deadline is not None:
                solver.setParam("limits/time", max(0., deadline - monotonic()))
            solver.optimize()
            status = solver.getStatus()
            if status == "infeasible" and side == "lb":
                if not hasattr(solver, "generateIIS"):
                    report["status"] = "iis_unavailable"
                    return failed
                solver.setParam("iis/silent", True)
                if deadline is not None:
                    solver.setParam("iis/time", max(0., deadline - monotonic()))
                iis = solver.generateIIS()
                if not (iis.isSubscipInfeasible() and iis.isSubscipIrreducible()):
                    return failed
                conflict = {row.name for row in iis.getSubscip().getConss()}
                eligible = sorted({owners[name] for name in conflict & owners.keys()})
                report["conflicts"].append(eligible)
                if not eligible:
                    report["status"] = "protected_conflict"
                    return failed
                # Prefer retaining earlier declarations when the IIS has ties.
                dropped.append(eligible[-1])
                break
            if status != "optimal":
                report["status"] = str(status)
                return failed
            result[f"point {side} dual"] = solver.getDualbound()
            result[f"point {side} primal"] = solver.getPrimalbound()
        else:
            report["status"] = "relaxed" if dropped else "feasible"
            return result

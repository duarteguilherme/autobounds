"""Population risk differences and exact constant-objective checks."""
from collections import defaultdict
from dataclasses import dataclass, replace
from fractions import Fraction
from math import prod
from operator import index

import networkx as nx

from .model import rational
from .results import SolverResult


@dataclass(frozen=True)
class IdentificationResult:
    """A formula alone, a verified point, or a reason for withholding a point.

    Risks are ordered by treatment level (0, 1). Support keys are assignments
    in the order given by support_variables. Only identified results have values.
    """
    status: str
    method: str
    formula: str = ""
    adjustment: tuple = ()
    support_variables: tuple = ()
    support: tuple = ()
    risks: tuple = ()
    value: Fraction | None = None
    exact: bool = False
    compatibility: str = "unchecked"
    reason: str = ""
    bounds: SolverResult | None = None
    steps: tuple = ()


def _joint(data, sizes):
    names = list(sizes)
    if not data.columns.is_unique or set(data.columns) != set(names + ["prob"]):
        raise ValueError("Provide all observed columns and prob exactly once")
    law = {}
    exact = True
    for *levels, probability in data[names + ["prob"]].itertuples(index=False, name=None):
        if any(not 0 <= y < sizes[v] or y != int(y) for v, y in zip(names, levels)):
            raise ValueError("Invalid level in observational table")
        key = tuple(map(int, levels))
        if key in law:
            raise ValueError("Duplicate observational cell")
        exact &= not isinstance(probability, float)
        mass = rational(probability)
        if mass < 0:
            raise ValueError("Negative probability")
        law[key] = mass
    if len(law) != prod(sizes.values()):
        raise ValueError("Complete joint table required, including explicit zeros")
    if sum(law.values()) != 1:
        raise ValueError("Population probabilities must sum to one")
    return [(dict(zip(names, key)), p) for key, p in law.items()], exact


def _margin(rows, names):
    masses = defaultdict(Fraction)
    for cell, p in rows:
        masses[tuple(cell[v] for v in names)] += p
    return masses


def _factorizes(dag, rows):
    # Check the product of the local kernels at every positive cell.
    # Unseen parent configurations can be completed by any normalized law.
    # Agreement on the support exhausts the product distribution's unit mass.
    fitted = [Fraction(1)] * len(rows)
    for v in sorted(dag.V):
        parents = tuple(sorted(dag.find_parents(v)))
        den = _margin(rows, parents)
        num = _margin(rows, parents + (v,))
        for i, (cell, p) in enumerate(rows):
            if p:
                key = tuple(cell[u] for u in parents)
                fitted[i] *= num[key + (cell[v],)] / den[key]
    return all(fitted[i] == p for i, (_, p) in enumerate(rows) if p)


def _graph_rule(dag, x, y):
    graph = nx.DiGraph()
    graph.add_nodes_from(dag.V | dag.U)
    graph.add_edges_from(dag.E)
    if not nx.is_directed_acyclic_graph(graph) or any(graph.in_degree(u) for u in dag.U):
        raise ValueError("Expected an acyclic graph with latent roots")
    if not nx.has_path(graph, x, y):
        return IdentificationResult("formula", "no_effect", "0")
    if not dag.U:
        parents = tuple(sorted(dag.find_parents(x)))
        adjustment = ", ".join(parents)
        kernel = f"P({y}=1 | {x}=a" + (f", {adjustment}" if parents else "") + ")"
        risk = f"sum_{{{adjustment}}} P({adjustment}) {kernel}" if parents else kernel
        return IdentificationResult("formula", "adjustment", f"R(1) - R(0), R(a) = {risk}",
                                    parents, (x,) + parents)
    if len(dag.V) == 3:
        m, = dag.V - {x, y}
        observed = {(a, b) for a, b in dag.E if a in dag.V}
        if (observed == {(x, m), (m, y)} and not dag.find_parents_u(m)
                and dag.find_parents_u(x) & dag.find_parents_u(y)):
            # This three-node model is saturated. One shared root can encode
            # natural X and all Y(m), independently of the mediator responses.
            formula = (f"R(1) - R(0), R(a) = sum_{{{m}}} P({m} | {x}=a) "
                       f"sum_t P({x}=t) P({y}=1 | {m}, {x}=t)")
            return IdentificationResult("formula", "front_door", formula,
                                        support_variables=(x, m))
    return IdentificationResult("unresolved", "graph", reason="No applicable graphical shortcut")


def _evaluate(rule, dag, rows, exact, x, y):
    if not dag.U and not _factorizes(dag, rows):
        return replace(rule, status="infeasible" if exact else "unresolved",
                       compatibility="incompatible" if exact else "unchecked",
                       reason="Joint law fails exact DAG factorization")
    if rule.method == "no_effect":
        if dag.U:
            return replace(rule, status="unresolved", reason="Latent compatibility unchecked")
        risk = _margin(rows, (y,))[1,]
        risks = (risk, risk)
    else:
        names = rule.support_variables
        mass = _margin(rows, names)
        outcome = _margin(rows, names + (y,))
        strata = _margin(rows, names[1:])
        support = tuple(sorted((key, p) for key, p in mass.items() if strata[key[1:]]))
        rule = replace(rule, support=support, compatibility="compatible")
        for key, p in support:
            if not p:
                assignment = ", ".join(f"{v}={k}" for v, k in zip(names, key))
                return replace(rule, status="unsupported", reason=f"P({assignment}) = 0")
        if rule.method == "adjustment":
            risks = tuple(sum(p * outcome[(a,) + z + (1,)] / mass[(a,) + z]
                              for z, p in strata.items() if p) for a in (0, 1))
        else:
            treatment = _margin(rows, (x,))
            risks = tuple(sum(mass[(a,) + z] / treatment[a,] * treatment[t,]
                              * outcome[(t,) + z + (1,)] / mass[(t,) + z]
                              for z, p in strata.items() if p for t in (0, 1))
                          for a in (0, 1))
    return replace(rule, status="identified", compatibility="compatible",
                   risks=risks, value=risks[1] - risks[0], exact=exact)


def identify_ate(dag, treatment, outcome, data=None, *, number_values=None,
                 fallback="none", maxtime=None):
    """Identify the binary risk difference from a complete population law.

    Without data return a graphical formula where available. Use fallback
    'bounds' to request numerical bounds when identification is unresolved.
    Use Bounder.identify() for problems with additional declarations.
    """
    if fallback not in ("none", "bounds"):
        raise ValueError("fallback must be 'none' or 'bounds'")
    if treatment == outcome or not {treatment, outcome} <= dag.V:
        raise ValueError("Treatment and outcome must be distinct observed nodes")
    sizes = dict.fromkeys(sorted(dag.V), 2)
    sizes.update({v: index(k) for v, k in (number_values or {}).items()})
    if (set(sizes) != dag.V or min(sizes.values()) < 2
            or sizes[treatment] != 2 or sizes[outcome] != 2):
        raise ValueError("Use binary treatment and outcome and valid observed cardinalities")
    rule = _graph_rule(dag, treatment, outcome)
    if data is None:
        return rule
    rows, exact = _joint(data, sizes)
    if rule.status == "formula":
        rule = _evaluate(rule, dag, rows, exact, treatment, outcome)
        if rule.status in ("identified", "infeasible"):
            return rule
        if not dag.U and rule.status == "unresolved":
            return rule
        if fallback == "none" and rule.status == "unsupported":
            return rule

    from .Bounder import Bounder
    problem = Bounder(dag, sizes)
    table = data.copy()
    table["prob"] = [p for _, p in rows]
    problem.load_data(table)
    problem.set_ate(treatment, outcome)
    if rule.status == "unsupported":
        return replace(rule, bounds=_bounds(problem.compile(), maxtime))
    result = problem.identify(fallback=fallback, maxtime=maxtime)
    return replace(result, exact=result.exact and exact)


def _bounds(model, maxtime):
    from .backends.scip import ScipBackend
    return ScipBackend().solve(model, verbose=False, maxtime=maxtime)


def _witness(model, values):
    """Verify a candidate with rational arithmetic, including variable bounds."""
    for v in model.variables:
        if ((v.lower is not None and values[v.name] < v.lower)
                or (v.upper is not None and values[v.name] > v.upper)):
            return False
    for row in model.constraints:
        value = row.expression.evaluate(values)
        if not {"==": value == 0, "<=": value <= 0, ">=": value >= 0}[row.relation]:
            return False
    return True


def _verified(reduced, values):
    """Reconstruct all eliminated coordinates without floating-point casts."""
    if not _witness(reduced.model, values):
        return False
    restored = reduced.restore_solution(values, exact=True)
    return (_witness(reduced.original, restored) and
            reduced.original.objective.evaluate(restored) == reduced.model.objective.constant)


def _reduce_target(model):
    """Try a single exact row-span check before iterative substitution.

    A constant pivot for the objective fixes its value even when nonlinear
    nuisance constraints remain. Keep every original row for feasibility.
    """
    from .reductions import ExpansionLimit, ReductionResult, _linear_basis
    if model.objective.degree == 1:
        try:
            basis = _linear_basis(model, 10000)
        except ExpansionLimit:
            basis = None
        if basis is not None:
            fixed = {name: expr.constant for name, expr in basis if not expr.degree}
            target = model.objective.substitute(fixed)
            if not target.degree:
                return ReductionResult(model, replace(model, objective=target),
                                       steps=(("row_span", str(target.constant)),))
    return model.linearize()


def identify_model(model, *, fallback="none", maxtime=None):
    """Certify uniqueness on the declared model, conditional on feasibility."""
    if fallback not in ("none", "bounds"):
        raise ValueError("fallback must be 'none' or 'bounds'")
    reduced = _reduce_target(model)
    m = reduced.model
    result = IdentificationResult("unresolved", "algebraic", steps=reduced.steps)
    if (any(row.expression.degree == 0 and not row.is_tautology for row in m.constraints)
            or ("skipped_inconsistent_exact_equalities",) in reduced.steps):
        return replace(result, status="infeasible", compatibility="incompatible",
                       reason="Contradictory exact constraints")
    if m.objective.degree:
        result = replace(result, reason="Exact reduction left a variable objective")
    else:
        values = {v.name: Fraction(0) for v in m.variables}
        result = replace(result, reason="Could not verify the reconstructed witness")
        if not _witness(m, values):
            from .backends.scip import ScipBackend
            solver = ScipBackend.build_model(m, "minimize")
            solver.hideOutput()
            if maxtime is not None:
                solver.setParam("limits/time", maxtime)
            solver.optimize()
            status = str(solver.getStatus())
            if status == "infeasible":
                return replace(result, status="infeasible", compatibility="numerically_infeasible",
                               reason="SCIP reported infeasibility")
            if solver.getNSols():
                values = {v.name: Fraction(solver.getVal(v)).limit_denominator(10**8)
                          for v in solver.getVars()}
            result = replace(result, reason=f"No verified rational witness (SCIP {status})")
        if _verified(reduced, values):
            return replace(result, status="identified", value=m.objective.constant, reason="",
                           exact=True, compatibility="compatible")
    if fallback == "bounds":
        result = replace(result, bounds=_bounds(model, maxtime))
    return result

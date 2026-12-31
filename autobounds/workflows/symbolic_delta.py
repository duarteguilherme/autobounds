"""Local smooth branches of symbolic bounds for directional inference."""
from itertools import product
from math import log, prod, sqrt

import numpy as np
import sympy as sp

from ..exceptions import UnsupportedModelError


class LocalTables:
    """Use the multinomial simplex to distinguish identities from switching guards."""

    def __init__(self, symbols, counts, kappa):
        self.symbols = symbols
        self.counts = counts
        self.kappa = sqrt(log(min(map(sum, counts)))) if kappa is None else kappa
        self.values = {}
        self.normalization = {}
        offset = 0
        for table in counts:
            group = symbols[offset:offset+len(table)]
            total = sum(table)
            self.values.update((x, sp.Rational(c, total)) for x, c in zip(group, table))
            self.normalization[group[-1]] = 1 - sum(group[:-1], sp.S.Zero)
            offset += len(table)
        self._rows = {}

    def row(self, expression):
        """Encode the first-order expansion f(p) + grad f(p)'(x-p)."""
        if expression not in self._rows:
            value = expression.xreplace(self.values)
            gradient = [expression.diff(x).xreplace(self.values) for x in self.symbols]
            intercept = value - sum(g*self.values[x] for g, x in zip(gradient, self.symbols))
            row = np.asarray([intercept, *gradient], dtype=float)
            if not np.isfinite(row).all():
                raise UnsupportedModelError("Nonfinite symbolic value or gradient")
            self._rows[expression] = row.tolist()
        return self._rows[expression]

    def separated(self, expression):
        """Exclude small estimated distances to zero on the multinomial scale."""
        expression = sp.cancel(expression.xreplace(self.normalization))
        if not expression.free_symbols:
            return expression != 0
        from .directional import _select
        value, scores = _select([self.row(expression)], self.counts, 0)
        return abs(value) > max(1e-12, self.kappa * np.linalg.norm(scores))

    def guard(self, condition):
        """Three-valued local truth. Reject ambiguous changes in the vertex set."""
        if condition in (sp.true, sp.false):
            return bool(condition)
        if isinstance(condition, (sp.And, sp.Or)):
            decisive = isinstance(condition, sp.Or)
            unknown = False
            for child in condition.args:
                state = self.guard(child)
                if state is decisive:
                    return decisive
                unknown |= state is None
            return None if unknown else not decisive
        delta = sp.expand((condition.lhs - condition.rhs).xreplace(self.normalization))
        if delta.free_symbols and not self.separated(delta):
            return None
        return bool(condition.xreplace(self.values))

    def envelope(self, lower, upper, family, *, vertices=False):
        if not lower or not upper:
            raise UnsupportedModelError("No finite symbolic candidates")
        return dict(counts=self.counts, family=family, vertices=vertices,
                    lower=[self.row(e) for e in lower], upper=[self.row(e) for e in upper],
                    violations=dict(equalities=0, inequalities=0, crossed_endpoints=False))

    def parametric(self, bounds):
        """Differentiate the max/min ratios only where the coefficient signs persist."""
        if any(not self.separated(e) or e.xreplace(self.values) <= 0 for e in bounds.positive):
            raise UnsupportedModelError("Root probability is too close to zero")
        lower, upper = [], []
        for equality, rows in ((True, bounds.equalities), (False, bounds.inequalities)):
            for row in rows:
                coefficient = row.coeff(bounds.target)
                if coefficient == 0:
                    continue
                if not self.separated(coefficient):
                    raise UnsupportedModelError("A symbolic denominator is weak or zero")
                ratio = sp.cancel(-row.subs(bounds.target, 0)/coefficient)
                if any(part.free_symbols and sp.Poly(part).total_degree() > 1
                       for part in sp.fraction(ratio)):
                    raise UnsupportedModelError(
                        "directional_delta requires affine or linear-fractional candidates")
                sign = coefficient.xreplace(self.values)
                if equality or sign > 0:
                    lower.append(ratio)
                if equality or sign < 0:
                    upper.append(ratio)
        try:
            bounds.evaluate(self.values)
        except ValueError as error:
            raise UnsupportedModelError(str(error)) from error
        return self.envelope(lower, upper, "fractional")

    def multilinear(self, bounds):
        """Combine valid vertices before differentiating to preserve common inputs."""
        if not bounds.compatibility.xreplace(self.values):
            raise UnsupportedModelError("No compatible multilinear vertex family")
        groups = []
        for family in bounds.factors:
            active = []
            for expression, condition in family:
                valid = self.guard(condition)
                if valid is None:
                    raise UnsupportedModelError("A vertex feasibility condition may switch")
                if valid:
                    active.append(expression)
            groups.append(active)
        if prod(map(len, groups)) > 10000:
            raise UnsupportedModelError("Too many multilinear derivative candidates")
        candidates = list(dict.fromkeys(bounds.coefficient * prod(group)
                                        for group in product(*groups)))
        return self.envelope(candidates, candidates, "multilinear", vertices=True)


def symbolic_ci(bounds, tables, *, nsamples=10000, seed=None, kappa=None):
    """Use one mapping of symbolic labels to positive cell counts per independent table."""
    from .directional import _intervals
    from ..multilinear import MultilinearBounds

    labels = {str(x): x for x in bounds.symbols}
    symbols, counts = [], []
    for i, table in enumerate(tables):
        if not table or any(not isinstance(c, (int, np.integer)) or c <= 0
                            for c in table.values()):
            raise ValueError("Provide positive integer cell counts")
        if any(x is not None and str(x) not in labels for x in table):
            raise ValueError("Unknown symbolic cell label")
        symbols.extend(labels[str(x)] if x is not None else sp.Dummy(f"other_{i}")
                       for x in table)
        counts.append(list(map(int, table.values())))
    if not counts or len(symbols) != len(set(symbols)) or not set(bounds.symbols) <= set(symbols):
        raise ValueError("Provide every symbolic cell exactly once")
    if (not isinstance(nsamples, int) or nsamples < 1
            or (kappa is not None and (not np.isfinite(kappa) or kappa < 0))):
        raise ValueError("Expected positive nsamples and finite nonnegative kappa")
    local = LocalTables(symbols, counts, kappa)
    envelope = (local.multilinear(bounds) if isinstance(bounds, MultilinearBounds)
                else local.parametric(bounds))
    result = _intervals(envelope, nsamples, seed, kappa)
    result["empirically_compatible"] = True
    result["inference"]["model_test_performed"] = False
    result["sample size n"] = sum(map(sum, counts))
    return result


def nonlinear_envelope(model, problem, counts, kappa, *, vertex_delta):
    """Separate N(q) - objvar D(q) from the protected data and assumption rows."""
    from dataclasses import replace
    from ..model import Polynomial, Term

    target_rows = [row for row in model.constraints
                   if any("objvar" in t.variables for t in row.expression.terms)]
    if len(target_rows) != 1 or target_rows[0].relation != "==":
        raise UnsupportedModelError("Expected one objective equation")
    row = target_rows[0]
    terms = row.expression.terms
    numerator = Polynomial(tuple(t for t in terms if "objvar" not in t.variables))
    denominator = Polynomial(tuple(Term(-t.coefficient,
                                        tuple(x for x in t.variables if x != "objvar"))
                                   for t in terms if "objvar" in t.variables))
    objective = next(v for v in model.variables if v.name == "objvar")
    if objective.lower is not None or objective.upper is not None:
        raise UnsupportedModelError("Nonlinear symbolic inference requires unrestricted limits")
    base = replace(model, variables=tuple(v for v in model.variables if v != objective),
                   constraints=tuple(r for r in model.constraints if r is not row),
                   objective=numerator)
    if any(r.expression.degree > 1 for r in base.constraints):
        raise UnsupportedModelError("Nonlinear data or assumption rows")
    symbols = tuple(sp.Symbol(p.name, real=True) for p in base.parameters)
    local = LocalTables(symbols, counts, kappa)
    if denominator.degree:
        if vertex_delta:
            raise UnsupportedModelError("vertex_delta requires a multilinear target")
        from ..backends.cdd_polyhedral import CddPolyhedralBackend
        if denominator.degree > 1 or numerator.degree > 1:
            raise UnsupportedModelError("Expected an affine numerator and denominator")
        solver = CddPolyhedralBackend()
        den = solver.solve(replace(base, objective=denominator))
        if len(den.lower_expressions) != 1 or den.lower_expressions != den.upper_expressions:
            raise UnsupportedModelError("The denominator is not point identified")
        d = den.lower_expressions[0]
        if d.xreplace(local.values) <= 0 or not local.separated(d):
            raise UnsupportedModelError("A symbolic denominator is weak or zero")
        num = solver.solve(base)
        if not num.lower_certificates or not num.upper_certificates:
            raise UnsupportedModelError("Missing finite numerator bounds")
        result = local.envelope([e/d for e in num.lower_expressions],
                                [e/d for e in num.upper_expressions], "fractional")
        from .directional import _violations
        result["violations"] = _violations(num, local.values)
        return result

    if not vertex_delta:
        raise UnsupportedModelError(
            "Fang–Santos inference requires an affine or linear-fractional target")
    if denominator.constant != 1 or problem.response_formulation != "full":
        raise UnsupportedModelError("Unsupported nonlinear response representation")
    from ..multilinear import MultilinearProgram
    names = {p.name: p for p in symbols}
    names.update({v.name: sp.Symbol(v.name) for v in base.variables if v.kind == "decision"})
    components = [tuple(names[x] for x in c if x in names) for c in problem.Parser.c_parameters]
    if any(not c for c in components):
        raise UnsupportedModelError("An entire component was excluded")
    blocks = tuple(c[:-1] for c in components)
    owner = {x: i for i, block in enumerate(blocks) for x in block}
    for c in components:
        names[c[-1].name] = 1 - sum(c[:-1], sp.S.Zero)

    def expression(poly):
        return sp.expand(sum((sp.Rational(t.coefficient)*prod(names[x] for x in t.variables)
                              for t in poly.terms), sp.S.Zero))

    target = expression(numerator)
    if (not target.free_symbols <= owner.keys()
            or any(b and sp.Poly(target, *b).total_degree() > 1 for b in blocks)):
        raise UnsupportedModelError("The target is nonlinear within a response block")
    equations = [[] for _ in blocks]
    inequalities = [[*b, 1 - sum(b, sp.S.Zero)] for b in blocks]
    allowed = set(owner) | set(symbols)
    for constraint in base.constraints:
        e = expression(constraint.expression)
        used = {owner[x] for x in e.free_symbols if x in owner}
        if len(used) > 1 or e.free_symbols - allowed:
            raise UnsupportedModelError("A constraint couples independent blocks")
        i = next(iter(used), 0)
        if e == 0:
            continue
        if constraint.relation == "==":
            equations[i].append(e)
        else:
            inequalities[i].append(-e if constraint.relation == "<=" else e)
    if not target.free_symbols:
        raise UnsupportedModelError("The normalized target is constant")
    bounds = MultilinearProgram(blocks, symbols, equations, inequalities, target).solve()
    return local.multilinear(bounds)

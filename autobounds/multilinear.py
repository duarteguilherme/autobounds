"""Exact multi-affine bounds on products of independent response polytopes."""
from dataclasses import dataclass
from functools import cached_property
from itertools import combinations, product
from math import comb, prod

import sympy as sp

from .exceptions import UnsupportedModelError
from .parametric import _model


def _vertices(block, equations, inequalities, budget):
    """Solve active bases and check every row, including dependent equations."""
    if not equations and len(inequalities) == len(block) + 1:
        # With only simplex rows the vertices are deterministic types.
        # The eliminated coordinate corresponds to the origin.
        budget(len(block) + 1)
        return tuple(({q: sp.S.One if q == vertex else sp.S.Zero for q in block}, sp.true)
                     for vertex in (*block, None))
    matrix, _ = sp.linear_eq_to_matrix(equations, block)
    pivots = matrix.T.rref()[1]
    fixed = [equations[i] for i in pivots]
    missing = len(block) - len(fixed)
    count = comb(len(inequalities), missing)
    budget(count)
    vertices = {}
    for active in combinations(inequalities, missing):
        a, b = sp.linear_eq_to_matrix([*fixed, *active], block)
        if a.det() == 0:
            continue
        point = tuple(map(sp.expand, a.inv() * b))
        if point in vertices:
            continue
        values = dict(zip(block, point))
        guard = sp.And(*(sp.Eq(sp.expand(e.xreplace(values)), 0) for e in equations),
                       *(sp.expand(e.xreplace(values)) >= 0 for e in inequalities))
        if guard is not sp.false:
            vertices[point] = (values, guard)
    return tuple(vertices.values())


def _interval_product(left, right):
    corners = [a * b for a, b in product(left, right)]
    return min(corners), max(corners)


@dataclass(frozen=True)
class MultilinearBounds:
    """Each factor has a finite family of (polynomial, feasibility condition) pairs."""
    symbols: tuple
    compatibility: object
    coefficient: object
    factors: tuple
    magnitude_bounds: tuple
    sharp: bool = True

    @cached_property
    def _endpoints(self):
        interval = None
        # Finite sentinels avoid spurious infinity products during partial
        # substitutions. The original response coordinates all lie in [0,1].
        for family, bound in zip(self.factors, self.magnitude_bounds):
            low = sp.Min(*(sp.Piecewise((v, g), (bound, True)) for v, g in family),
                         evaluate=False)
            high = sp.Max(*(sp.Piecewise((v, g), (-bound, True)) for v, g in family),
                          evaluate=False)
            if interval is None:
                interval = (low, high) if self.coefficient > 0 else (high, low)
                interval = tuple(self.coefficient * v for v in interval)
            else:
                corners = [a * b for a, b in product(interval, (low, high))]
                interval = (sp.Min(*corners, evaluate=False), sp.Max(*corners, evaluate=False))
        if not self.symbols:
            return tuple(v.doit() for v in interval)
        return tuple(sp.Piecewise((v, self.compatibility), (sp.nan, True))
                     for v in interval)

    @property
    def lower(self):
        return self._endpoints[0]

    @property
    def upper(self):
        return self._endpoints[1]

    def directional_ci(self, tables, *, nsamples=10000, seed=None, kappa=None):
        """Use complete independent multinomial count tables keyed by symbolic labels."""
        from .workflows.symbolic_delta import symbolic_ci
        return symbolic_ci(self, tables, nsamples=nsamples, seed=seed, kappa=kappa)

    def evaluate(self, probabilities):
        """Check compatibility before evaluating the exact conditional candidates."""
        values = {str(k): sp.Rational(str(v)) for k, v in probabilities.items()}
        missing = {str(p) for p in self.symbols} - values.keys()
        if missing:
            raise ValueError(f"Missing probabilities: {sorted(missing)}")
        sub = {p: values[str(p)] for p in self.symbols}
        if not self.compatibility.xreplace(sub):
            raise ValueError("Data incompatible with the declared model")
        interval = (self.coefficient,) * 2
        for family in self.factors:
            active = [v.xreplace(sub) for v, g in family if g.xreplace(sub)]
            interval = _interval_product(interval, (min(active), max(active)))
        return tuple(map(float, interval))


@dataclass(frozen=True)
class MultilinearProgram:
    """Fixed affine constraints in each block, with symbolic right-hand sides."""
    blocks: tuple
    symbols: tuple
    equations: tuple
    inequalities: tuple
    target: object

    @classmethod
    def detect(cls, problem, target):
        """Use simplex normalization before testing separability and degree."""
        if problem._homogeneity or problem._positive_roots:
            return None
        owner = problem._component_of
        if len({owner[q] for q in target.free_symbols}) < 2:
            return None
        blocks = tuple(tuple(problem._symbols[name] for name in c[:-1])
                       for c in problem._components)
        if any(block and sp.Poly(target, *block).total_degree() > 1 for block in blocks):
            return None
        labeled = {**problem._data, **problem._constraints}
        symbols = tuple(sp.Symbol(label, real=True) for label in labeled)
        equations = [[] for _ in blocks]
        inequalities = [[*block, 1 - sum(block, sp.S.Zero)] for block in blocks]
        rows = [(e - p, '==') for e, p in zip(labeled.values(), symbols)]
        rows.extend((e, '==') for e in problem._zero_events)
        rows.extend(problem._assumptions)
        for expression, relation in rows:
            e = sp.expand(expression.xreplace(problem._normalization))
            used = {owner[q] for q in e.free_symbols if q in owner}
            if len(used) > 1 or (e.free_symbols and sp.Poly(e).total_degree() > 1):
                return None
            i = next(iter(used), 0)
            if relation == '==':
                equations[i].append(e)
            else:
                inequalities[i].append(-e if relation == '<=' else e)
        return cls(blocks, symbols, tuple(map(tuple, equations)),
                   tuple(map(tuple, inequalities)), target)

    def compile(self):
        """Keep the original product restrictions for a numerical cross-check."""
        return _model(sum(self.blocks, ()), self.symbols, sum(self.equations, ()),
                      sum(self.inequalities, ()), self.target)

    def solve(self, *, max_candidates=10000):
        """Enumerate complete families or stop before returning partial bounds."""
        if type(max_candidates) is not int or max_candidates < 1:
            raise ValueError("max_candidates must be a positive integer")
        remaining = max_candidates

        def reserve(count):
            nonlocal remaining
            remaining -= count
            if remaining < 0:
                raise UnsupportedModelError("Multilinear enumeration exceeds max_candidates")

        vertices = {}
        compatible = []
        for i, block in enumerate(self.blocks):
            eq, ge = self.equations[i], self.inequalities[i]
            if not block or (not eq and len(ge) == len(block) + 1
                             and self.target.free_symbols.isdisjoint(block)):
                compatible.extend(sp.Eq(e, 0) for e in eq)
                if not block:
                    compatible.extend(e >= 0 for e in ge)
                continue
            vertices[i] = _vertices(block, eq, ge, reserve)
            compatible.append(sp.Or(*(guard for _, guard in vertices[i])))
        if sp.And(*compatible) is sp.false:
            raise ValueError("Incompatible response constraints")

        # Multi-affinity implies that distinct nonconstant factors cannot
        # share a block. Optimize each factor once, even for signed products.
        coefficient, factors = sp.factor_list(self.target)
        families = []
        bounds = []
        for factor, _ in factors:
            bounds.append(1 + sum(abs(c) for c in sp.Poly(factor).coeffs()))
            groups = [vertices[i] for i, block in enumerate(self.blocks)
                      if not factor.free_symbols.isdisjoint(block)]
            reserve(prod(map(len, groups)))
            candidates = {}
            for selection in product(*groups):
                point = {q: v for values, _ in selection for q, v in values.items()}
                value = sp.expand(factor.xreplace(point))
                guard = sp.And(*(g for _, g in selection))
                candidates.setdefault(value, []).append(guard)
            families.append(tuple((v, sp.Or(*guards)) for v, guards in candidates.items()))
        return MultilinearBounds(self.symbols, sp.And(*compatible), coefficient,
                                  tuple(families), tuple(bounds))

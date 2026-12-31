"""Experimental algebraic reductions for rectangular projection. No API changes."""
from itertools import combinations, product
from math import comb, prod
from time import perf_counter
import warnings

import networkx as nx
import numpy as np
import pandas as pd
from scipy.optimize import linprog, OptimizeWarning

from autobounds import Bounder
from autobounds.workflows.projection import add_projection_constraints, clopper_pearson
from examples.nonlinear_projection import design, sharp


def reduced_model(name, table, graph, counts):
    problem = Bounder(graph)
    add_projection_constraints(problem, table.loc[table.index.repeat(counts)])
    if name in ('parallel', 'benefit', 'ties', 'sparse'):
        problem.set_estimand(problem.p('Y(X=1)=1&Y(X=0)=0'))
    else:
        problem.set_ate('X', 'Y')
    return problem.write_program().linearize().model


def optimize(c, system):
    a, b, e, f = system
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', category=OptimizeWarning, message='Unrecognized options.*')
        result = linprog(c, A_ub=a, b_ub=b, A_eq=e, b_eq=f, bounds=(None, None),
                         method='highs', options={'threads': 1})
    if not result.success:
        raise ValueError(result.message)
    return result.x


def linear_system(variables, rows):
    """Keep all affine rows and bounds belonging to one connected component."""
    dim = len(variables)
    index = {v.name: i for i, v in enumerate(variables)}
    eq, le = [], []
    for v in variables:
        if v.lower is None or v.upper is None:
            raise ValueError('Expected bounded response probabilities')
        vec = np.zeros(dim+1)
        vec[index[v.name]] = 1
        for sign, bound in [(1, v.upper), (-1, v.lower)]:
            vec[-1] = float(bound)
            le.append(sign*vec)
    for row in rows:
        names = {n for term in row.expression.terms for n in term.variables}
        if not names:
            if not row.is_tautology:
                raise ValueError('Infeasible constant')
            continue
        if names.isdisjoint(index):
            continue
        vec = np.zeros(dim+1)
        for term in row.expression.terms:
            if term.variables:
                vec[index[term.variables[0]]] += float(term.coefficient)
            else:
                vec[-1] -= float(term.coefficient)
        if row.relation == '==':
            eq.append(vec)
        else:
            le.append(vec if row.relation == '<=' else -vec)
    a = np.unique(le, axis=0)
    e = np.array(eq).reshape(-1, dim+1)
    return a[:, :-1], a[:, -1], e[:, :-1], e[:, -1]


def vertices(system):
    """Enumerate active bases in a small bounded polytope, including faces."""
    a, b, e, f = system
    dim = a.shape[1]
    if len(e):
        # Retain an independent equality basis. Test all rows afterwards.
        from scipy.linalg import qr
        indices = qr(e.T, pivoting=True)[2][:np.linalg.matrix_rank(e)]
        e0, f0 = e[indices], f[indices]
    else:
        e0, f0 = e, f
    k = dim-len(e0)
    if dim > 6 or comb(len(a), k) > 20000:
        raise ValueError('Enumeration budget exceeded')
    bases = np.array(list(combinations(range(len(a)), k)), dtype=int)
    lhs = np.concatenate([np.broadcast_to(e0, (len(bases), *e0.shape)), a[bases]], axis=1)
    rhs = np.concatenate([np.broadcast_to(f0, (len(bases), len(f0))), b[bases]], axis=1)
    nonsingular = np.linalg.matrix_rank(lhs) == dim
    points = np.linalg.solve(lhs[nonsingular], rhs[nonsingular, :, None])[:, :, 0]
    valid = ((points @ a.T <= b + 1e-9).all(axis=1)
             & (np.abs(points @ e.T - f) <= 1e-9).all(axis=1))
    points = points[valid]
    if not len(points):
        raise ValueError('No feasible vertices found')
    return points[np.unique(points.round(12), axis=0, return_index=True)[1]]


def block_extrema(model):
    """Optimize a separately affine objective over independent affine blocks."""
    variables = {v.name: v for v in model.variables}
    target, = model.objective.terms
    if target.variables != ('objvar',) or target.coefficient != 1:
        raise ValueError('Expected an objective variable')
    obj = variables.pop('objvar')
    if obj.lower is not None or obj.upper is not None:
        raise ValueError('Constrained objective')
    graph = nx.Graph()
    graph.add_nodes_from(variables)
    objective, rows = None, []
    for row in model.constraints:
        terms = row.expression.terms
        links = [t for t in terms if 'objvar' in t.variables]
        if links:
            if (objective is not None or row.relation != '==' or len(links) != 1
                    or links[0].variables != ('objvar',)):
                raise ValueError('Constrained objective')
            objective = [(float(-t.coefficient/links[0].coefficient), t.variables)
                         for t in terms if t != links[0]]
            continue
        if row.expression.degree > 1:
            raise ValueError('Nonlinear feasibility constraint')
        rows.append(row)
        nx.add_path(graph, [n for t in terms for n in t.variables])
    if objective is None:
        raise ValueError('Missing objective definition')
    active = {n for _, names in objective for n in names}
    blocks = []
    for component in nx.connected_components(graph):
        names = sorted(component)
        system = linear_system([variables[n] for n in names], rows)
        if active.isdisjoint(names):
            optimize(np.zeros(len(names)), system)
            continue
        if any(sum(n in component for n in group) > 1 for _, group in objective):
            raise ValueError('Repeated block in a monomial')
        blocks.append((names, system))
    if not blocks:
        raise ValueError('Constant objective')
    blocks.sort(key=lambda block: len(block[0]))
    residual, system = blocks.pop()
    choices = [vertices(poly) for _, poly in blocks]
    total = prod(map(len, choices))
    if total > 500:
        raise ValueError('Vertex product budget exceeded')
    combinations_ = list(product(*[range(len(v)) for v in choices]))
    values = {}
    for j, (names, _) in enumerate(blocks):
        mat = choices[j][[idx[j] for idx in combinations_]]
        values.update(zip(names, mat.T))
    costs = np.zeros((total, len(residual)+1))
    for coeff, group in objective:
        col = -1
        for name in group:
            if name in values:
                coeff = coeff*values[name]
            else:
                col = residual.index(name)
        costs[:, col] += coeff
    # A direct sum solves all candidate LPs in one call per direction.
    from scipy.sparse import eye, kron
    a, b, e, f = system
    identity = eye(total)
    batched = (kron(identity, a), np.tile(b, total), kron(identity, e), np.tile(f, total))
    bounds = []
    for sign in (1, -1):
        points = optimize(sign*costs[:, :-1].ravel(), batched).reshape(total, -1)
        bounds.append(np.min(sign*(np.sum(points*costs[:, :-1], axis=1)+costs[:, -1])))
    return np.array([bounds[0], -bounds[1]]), total


def napkin_outer(counts, bins=32, alpha=.05):
    """Outer ATE enclosure using X(z) independent of Y(x) for binary napkin.

    No positivity assumption. A possible zero denominator leaves [0,1].
    """
    levels = [counts.reshape(k, 2, -1).sum(axis=2) for k in (1, 2, 4, 8)]
    cells = np.vstack(levels)
    lo, hi = clopper_pearson(cells[:, 1], cells.sum(axis=1), 15, alpha)
    # At fixed z, P(Y_x=1) averages the two Y risks with weights
    # P(W=w) P(X=x|w,z). Bound the normalized weight on w=1 in each bin.
    edges = np.linspace(lo[0], hi[0], bins+1)
    l, h = lo[3:7].reshape(2, 2), hi[3:7].reshape(2, 2)
    xl, xh = np.stack([1-h, l], axis=-1), np.stack([1-l, h], axis=-1)
    yl, yh = lo[7:].reshape(2, 2, 2), hi[7:].reshape(2, 2, 2)

    def weight(p, q0, q1):
        t = p[:, None, None]
        numerator = t*q1
        denom = numerator+(1-t)*q0
        return numerator/np.where(denom > 0, denom, 1)

    wl = weight(edges[:-1], xh[0], xl[1])
    wh = weight(edges[1:], xl[0], xh[1])
    possible_zero = ((edges[:-1, None, None]*xl[1]
                      + (1-edges[1:, None, None])*xl[0]) == 0)

    def mix(y, w):
        return y[0]*(1-w)+y[1]*w
    lower = np.where(possible_zero, 0, np.minimum(mix(yl, wl), mix(yl, wh))).max(axis=1)
    upper = np.where(possible_zero, 1, np.maximum(mix(yh, wl), mix(yh, wh))).min(axis=1)
    feasible = (lower <= upper+1e-12).all(axis=1)
    if not feasible.any():
        raise ValueError('Disjoint risk bounds across z')
    return np.array([(lower[:, 1]-upper[:, 0])[feasible].min(),
                     (upper[:, 1]-lower[:, 0])[feasible].max()])


def benchmark():
    baseline = pd.read_csv('reports/nonlinear-stress.csv')
    rows = []
    for name in ('frontdoor', 'parallel', 'napkin'):
        graph, table, p, truth = design(name)
        graph.order = list(table.columns)
        if name == 'parallel':
            from examples.nonlinear_projection import parallel_truth
            target = parallel_truth()
        else:
            target = (truth, truth)
        for r in baseline[baseline.projected & (baseline.case == name)].itertuples():
            counts = np.random.default_rng(r.seed).multinomial(1000, p)
            start = perf_counter()
            if name == 'napkin':
                bounds, size = napkin_outer(counts), 0
            else:
                bounds, size = block_extrema(reduced_model(name, table, graph, counts))
            seconds = perf_counter()-start
            if name == 'frontdoor':
                np.testing.assert_allclose(bounds, sharp(name, counts[None], True)[0], atol=1e-7)
            rows.append(dict(case=name, seed=r.seed, vertices=size, seconds=seconds,
                             lo=bounds[0], hi=bounds[1], width=bounds[1]-bounds[0],
                             covered=bounds[0] <= target[0] and bounds[1] >= target[1],
                             scip_seconds=r.seconds, scip_width=r.hi-r.lo,
                             scip_inner=r.hi_primal-r.lo_primal,
                             violation=max(bounds[0]-r.lo_primal, r.hi_primal-bounds[1], 0),
                             outside=max(r.lo-bounds[0], bounds[1]-r.hi, 0)))
    df = pd.DataFrame(rows)
    df.to_csv('reports/projection-reductions.csv', index=False)
    print(df.groupby('case').median().T)
    print(df.groupby('case')[['covered','violation','outside']].agg(['mean','max']))


def pooled_parallel(graph, counts, alpha=.05):
    """Parent-only CP intervals for the independent binary mediator graph."""
    problem = Bounder(graph)
    t = counts.reshape(2, 2, 2, 2)
    cells = np.vstack([t.sum(axis=(2, 3)), t.sum(axis=(1, 3)), t.sum(axis=0).reshape(4, 2)])
    # X prevalence is free and drops from this interventional estimand.
    lo, hi = clopper_pearson(cells[:, 1], cells.sum(axis=1), 8, alpha)
    events = [f'{v}(X={x})=1' for v in ('M', 'N') for x in range(2)]
    events += [f'Y(M={m},N={n})=1' for m, n in product(range(2), repeat=2)]
    for event, left, right in zip(events, lo, hi):
        if left > 0:
            problem.add_assumption(problem.p(event), '>=', float(left))
        if right < 1:
            problem.add_assumption(problem.p(event), '<=', float(right))
    problem.set_estimand(problem.p('Y(X=1)=1&Y(X=0)=0'))
    return block_extrema(problem.write_program().linearize().model)[0]


def pooling_benchmark():
    from examples.nonlinear_projection import parallel_truth
    ref = pd.read_csv('reports/projection-reductions.csv')
    graph, table, p, _ = design('parallel')
    graph.order = list(table.columns)
    target = parallel_truth()
    rows = []
    for r in ref[ref.case == 'parallel'].itertuples():
        counts = np.random.default_rng(r.seed).multinomial(1000, p)
        start = perf_counter()
        lo, hi = pooled_parallel(graph, counts)
        rows.append(dict(seed=r.seed, seconds=perf_counter()-start,
                         lo=lo, hi=hi, covered=lo <= target[0] and hi >= target[1],
                         width=hi-lo, original=r.width))
    df = pd.DataFrame(rows)
    df.to_csv('reports/projection-pooling.csv', index=False)
    print(df.mean(), (df.width < df.original).mean())


def paired_timing():
    """Run both methods serially in the same process and fix topological order."""
    from examples.nonlinear_projection import solve
    records = []
    for name in ('frontdoor', 'parallel', 'napkin'):
        graph, table, p, _ = design(name)
        graph.order = list(table.columns)
        for seed in range(8000, 8010):
            counts = np.random.default_rng(seed).multinomial(1000, p)
            for fast in [seed % 2 == 0, seed % 2 != 0]:
                start = perf_counter()
                if fast:
                    if name == 'napkin':
                        lo, hi = napkin_outer(counts)
                    else:
                        (lo, hi), _ = block_extrema(reduced_model(name, table, graph, counts))
                    elapsed = perf_counter()-start
                else:
                    scip = solve(graph, table, counts, name, True, .25)
            records.append(dict(case=name, seed=seed, seconds=elapsed, lo=lo, hi=hi,
                                **{'scip_'+k: v for k, v in scip.items()}))
    frame = pd.DataFrame(records)
    frame.to_csv('reports/projection-paired.csv', index=False)
    print(frame.groupby('case')[['seconds', 'scip_seconds']].median())


def napkin_feasibility():
    """Check the original nonlinear model independently of the outer interval."""
    from dataclasses import replace
    from autobounds.backends.scip import ScipBackend
    from autobounds.model import Polynomial
    graph, table, p, _ = design('napkin')
    records = []
    for seed in range(8000, 8100):
        counts = np.random.default_rng(seed).multinomial(1000, p)
        start = perf_counter()
        lo, hi = napkin_outer(counts)
        model = reduced_model('napkin', table, graph, counts)
        feasibility = replace(model, objective=Polynomial(()))
        solver = ScipBackend.build_model(feasibility, 'minimize')
        solver.hideOutput()
        solver.setRealParam('limits/time', .25)
        solver.optimize()
        records.append(dict(seed=seed, seconds=perf_counter()-start,
                            status=str(solver.getStatus()), witness=solver.getNSols() > 0,
                            lo=lo, hi=hi))
    df = pd.DataFrame(records)
    df.to_csv('reports/napkin-feasibility.csv', index=False)
    print(df.groupby(['status', 'witness']).seconds.agg(['size', 'median']))


if __name__ == '__main__':
    benchmark()
    pooling_benchmark()
    paired_timing()
    napkin_feasibility()

"""Stress-test nonlinear programs and compare simultaneous 95% coverage."""
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
from itertools import product
from time import perf_counter

import numpy as np
import pandas as pd

from autobounds import Bounder, DAG
from autobounds.backends.scip import ScipBackend
from autobounds.workflows.projection import add_projection_constraints, clopper_pearson
from autobounds.workflows.subsampling import recentered_scale
from examples.rectangular_identification import fixture, front_door, napkin


def design(name):
    if name in ('napkin', 'frontdoor'):
        graph, table, truth = fixture(napkin if name == 'napkin' else front_door)
        return graph, table.drop(columns='prob'), table.prob.to_numpy(float), float(truth)
    parallel = name == 'parallel'
    graph = DAG('X -> M, X -> N, M -> Y, N -> Y' if parallel else 'X -> M, X -> Y, M -> Y')
    names = 'XMNY' if parallel else 'XMY'
    table = pd.DataFrame(product(range(2), repeat=len(names)), columns=list(names))
    def prob(bit, risk):
        return risk if bit else 1-risk
    def cell(x, m, *tail):
        pm = (.2, .75) if name != 'sparse' else (.002, .998)
        if parallel:
            n, y = tail
            return .5*prob(m, pm[x])*prob(n, .3+.4*x)*prob(y, .1+.6*(m != n))
        risks = {'benefit': [.1, .6, .35, .85], 'ties': [.5]*4,
                 'sparse': [.1, .6, .35, .85], 'rare': [0, 0, .002, .002]}
        return .5*prob(m, pm[x])*prob(tail[0], risks[name][2*x+m])
    p = np.array([cell(*r) for r in table.itertuples(index=False, name=None)])
    return graph, table, p, None


def solve(graph, table, counts, name, projected, limit):
    start = perf_counter()
    problem = Bounder(graph)
    if projected:
        add_projection_constraints(problem, table.loc[table.index.repeat(counts)])
    else:
        data = table.assign(prob=[Fraction(int(k), int(counts.sum())) for k in counts])
        problem.load_data(summary=data)
    if name in ('napkin', 'frontdoor'):
        problem.set_ate('X', 'Y')
    else:
        problem.set_estimand(problem.p('Y(X=1)=1&Y(X=0)=0'))
    model = problem.write_program().linearize().model
    row = dict(degree=max([model.objective.degree]+[c.expression.degree for c in model.constraints]),
               variables=len(model.variables))
    for side, sense in [('lo', 'minimize'), ('hi', 'maximize')]:
        solver = ScipBackend.build_model(model, sense)
        solver.hideOutput()
        solver.setRealParam('limits/time', limit)
        solver.optimize()
        row[side+'_status'] = str(solver.getStatus())
        row[side] = solver.getDualbound() if abs(solver.getDualbound()) < 1e19 else np.nan
        row[side+'_primal'] = solver.getPrimalbound() if solver.getNSols() else np.nan
    row['seconds'] = perf_counter()-start
    return row


def timing(name):
    graph, table, p, truth = design(name)
    rng = np.random.default_rng(7743)
    counts = rng.multinomial(1000, p)
    rows = []
    for i, sample in enumerate([counts, counts, *rng.multivariate_hypergeometric(counts, 125, 19)]):
        row = solve(graph, table, sample, name, i == 0, 2 if i == 0 else .5)
        rows.append(dict(case=name, run=i, **row))
        if i < 2:
            print(name, i, row, flush=True)
    return rows


def timings():
    with ProcessPoolExecutor(6) as pool:
        rows = pool.map(timing, ['benefit', 'ties', 'sparse', 'frontdoor', 'napkin', 'parallel'])
        pd.DataFrame([r for group in rows for r in group]).to_csv(
            'reports/nonlinear-timing.csv', index=False)


def parallel_truth():
    """Enumerate extreme binary mediator couplings, then optimize Y by LP."""
    import warnings
    from scipy.optimize import linprog, OptimizeWarning

    def couplings(a, b):
        for t in [max(0, a+b-1), min(a, b)]:
            yield np.array([[1-a-b+t, b-t], [a-t, t]])
    y = np.array(list(product(range(2), repeat=4)))
    endpoints = []
    for m, n in product(couplings(.2, .75), couplings(.3, .7)):
        c = np.einsum('ij,ki,kj->k', np.kron(m, n), 1-y, y)
        for sign in [1, -1]:
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", category=OptimizeWarning,
                                        message="Unrecognized options.*")
                res = linprog(sign*c, A_eq=np.vstack([np.ones(16), y.T]),
                              b_eq=[1, .1, .7, .7, .1], options={"threads": 1})
            assert res.success
            endpoints.append(sign*res.fun)
    return min(endpoints), max(endpoints)


def stress(task):
    name, seed = task
    graph, table, p, _ = design(name)
    counts = np.random.default_rng(seed).multinomial(1000, p)
    rows = []
    for projected in [True, False]:
        result = solve(graph, table, counts, name, projected, .25)
        rows.append(dict(case=name, seed=seed, projected=projected, **result))
    return rows


def stress_runs():
    tasks = [(name, seed) for seed in range(8000, 8100)
             for name in ('parallel', 'napkin', 'frontdoor')]
    with ProcessPoolExecutor(8) as pool:
        pd.DataFrame([r for group in pool.map(stress, tasks) for r in group]).to_csv(
            'reports/nonlinear-stress.csv', index=False)


def intervals(counts, projected):
    """Order is X, M|X and Y|X,M. Empty prefixes retain the full unit interval."""
    levels = [counts.reshape(len(counts), k, 2, -1).sum(axis=-1) for k in (1, 2, 4)]
    cells = np.concatenate(levels, axis=1)
    total = cells.sum(axis=2)
    if projected:
        return clopper_pearson(cells[:, :, 1], total, 7)
    lo = cells[:, :, 1]/np.where(total > 0, total, 1)
    return lo, lo + (total == 0)


def sharp(name, counts, projected=False):
    """Exact extrema of the binary mediator problems, including support holes."""
    lo, hi = intervals(counts, projected)
    if name == 'frontdoor':
        diffs = [lo[:, 2]-hi[:, 1], hi[:, 2]-lo[:, 1]]
        values = []
        for x in [lo[:, 0], hi[:, 0]]:
            for a, b in [(lo, hi), (hi, lo)]:
                delta = (1-x)*(a[:, 4]-b[:, 3]) + x*(a[:, 6]-b[:, 5])
                values.extend(d*delta for d in diffs)
        return np.column_stack([np.min(values, axis=0), np.max(values, axis=0)])

    # M coupling coordinates are a=P(M0=1), b=P(M1=1), t=P(both).
    # Frechet envelopes break at a=b and a+b=1. Include intersections
    # with each rectangle edge. Each envelope can be optimized separately.
    al, bl = lo[:, 1:3].T
    ah, bh = hi[:, 1:3].T
    corners = list(product([al, ah], [bl, bh]))
    if projected:
        for a in (al, ah):
            corners.extend((a, np.clip(v, bl, bh)) for v in (a, 1-a))
        for b in (bl, bh):
            corners.extend((np.clip(v, al, ah), b) for v in (b, 1-b))
    # A shared uniform threshold realizes all four pairwise lower costs.
    # Reversing the threshold in the treatment arm realizes all upper costs.
    low_cost = np.maximum(0, lo[:, None, 5:7]-hi[:, 3:5, None])
    high_cost = np.minimum(hi[:, None, 5:7], 1-lo[:, 3:5, None])
    lower, upper = np.ones(len(counts)), np.zeros(len(counts))
    for a, b in corners:
        for t in (np.maximum(0, a+b-1), np.minimum(a, b)):
            weights = np.stack([1-a-b+t, b-t, a-t, t], axis=1).reshape(-1, 2, 2)
            lower = np.minimum(lower, np.sum(weights*low_cost, axis=(1, 2)))
            upper = np.maximum(upper, np.sum(weights*high_cost, axis=(1, 2)))
    return np.column_stack([lower, upper])


def coverage():
    records = []
    for name in ['benefit', 'ties', 'sparse', 'rare', 'frontdoor']:
        _, _, p, _ = design(name)
        truth = sharp(name, p[None])[0]
        rng = np.random.default_rng(7743)
        counts = rng.multinomial(1000, p, size=2000)
        start = perf_counter()
        projected = sharp(name, counts, True)
        elapsed = perf_counter()-start
        start = perf_counter()
        points = sharp(name, counts)
        subs = []
        for sample, point in zip(counts, points):
            draws = rng.multivariate_hypergeometric(sample, 125, 499)
            q = np.quantile(sharp(name, draws)-point, [.975, .025], axis=0).diagonal()
            subs.append(point - recentered_scale(1000, 125)/np.sqrt(1000)*q)
        for method, bounds, seconds in [('projection', projected, elapsed),
                                        ('subsampling', np.array(subs), perf_counter()-start)]:
            left, right = bounds.T
            covered = (left <= truth[0]+1e-8) & (right >= truth[1]-1e-8)
            valid = right >= left-1e-8
            records.append(dict(case=name, method=method, lower=truth[0], upper=truth[1],
                                coverage=covered.mean(), returned=valid.mean(),
                                width=(right-left)[valid].mean(), ms=seconds/2))
    pd.DataFrame(records).to_csv('reports/nonlinear-coverage.csv', index=False)


if __name__ == '__main__':
    timings()
    stress_runs()
    coverage()

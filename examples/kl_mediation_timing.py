"""Time the compiled five-level mediation model with linear and exponential cones."""
from time import perf_counter

import clarabel as cb
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import chi2

from autobounds import Bounder
from autobounds.Q import Query
from autobounds.workflows.projection import add_projection_constraints
from examples.five_level_mediation import natural_direct_effect
from examples.kl_stress import factors, fixture


def matrices(model, weights, counts):
    """Keep the original joint likelihood and affine AutoBounds constraints."""
    index = {v.name: i for i, v in enumerate(model.variables)}
    d = len(index)
    size = d + len(weights)

    def linear(poly):
        if poly.degree > 1:
            raise ValueError('Nonlinear response program')
        row = np.zeros(size)
        constant = 0.
        for term in poly.terms:
            if term.variables:
                row[index[term.variables[0]]] += float(term.coefficient)
            else:
                constant += float(term.coefficient)
        return row, constant

    eq, le, exp = [], [], []
    for con in model.constraints:
        row, offset = linear(con.expression)
        if con.relation == '==':
            eq.append((row, -offset))
        elif con.relation == '<=':
            le.append((row, -offset))
        elif con.relation == '>=':
            le.append((-row, offset))
        else:
            raise ValueError(con.relation)
    eye = np.eye(size)
    for i, var in enumerate(model.variables):
        if var.lower is not None:
            le.append((-eye[i], -float(var.lower)))
        if var.upper is not None:
            le.append((eye[i], float(var.upper)))
    if weights:
        # Each cone imposes exp(t) <= mass for a log-likelihood factor.
        n = counts.sum()
        freq = counts[counts > 0]/n
        threshold = chi2.isf(.05, len(counts)-1)/(2*n) - freq @ np.log(freq)
        budget = np.zeros(size)
        for i, (group, weight) in enumerate(weights.items(), d):
            mass = np.zeros(size)
            mass[[index[v] for v in group]] = 1.
            budget[i] = -weight/n
            exp.extend([(-eye[i], 0.), (np.zeros(size), 1.), (-mass, 0.)])
        le.append((budget, threshold))
    cones = [cb.ZeroConeT(len(eq)), cb.NonnegativeConeT(len(le))]
    cones.extend(cb.ExponentialConeT() for _ in weights)
    rows, b = zip(*(eq + le + exp))
    c, offset = linear(model.objective)
    return c, offset, sparse.csc_matrix(np.stack(rows)), np.array(b), cones


def benchmark(seed, kl):
    graph, table, p, sizes = fixture('five')
    graph.order = list(table.columns)
    counts = np.random.default_rng(seed).multinomial(1000, p)
    start = perf_counter()
    problem = Bounder(graph, sizes)
    weights = {}
    if kl:
        weights = factors(problem, table, counts)
        for group in weights:
            problem.add_assumption(Query([(1, [v]) for v in group]), '<=', 1)
    else:
        add_projection_constraints(problem, table.loc[table.index.repeat(counts)])
    problem.set_estimand(natural_direct_effect(problem))
    model = problem.write_program().compile()
    compiled = perf_counter()
    c, offset, a, b, cones = matrices(model, weights, counts)
    zero = sparse.csc_matrix((len(c), len(c)))
    settings = cb.DefaultSettings()
    settings.max_threads = 1
    settings.verbose = False
    ready = perf_counter()
    row = dict(seed=seed, method='KL' if kl else 'CP', variables=len(model.variables),
               compile_ms=1000*(compiled-start), convert_ms=1000*(ready-compiled))
    for side, sign in [('lo', 1), ('hi', -1)]:
        res = cb.DefaultSolver(zero, sign*c, a, b, cones, settings).solve()
        row[side+'_status'] = str(res.status)
        if str(res.status) not in ('Solved', 'AlmostSolved'):
            raise RuntimeError(res.status)
        row[side] = offset + sign*res.obj_val_dual
        row[side+'_primal'] = offset + sign*res.obj_val
    end = perf_counter()
    row.update(solve_ms=1000*(end-ready), total_ms=1000*(end-start))
    return row


if __name__ == '__main__':
    results = pd.DataFrame([benchmark(seed, kl) for seed in range(9000, 9030)
                            for kl in (bool(seed % 2), not bool(seed % 2))])
    results.to_csv('reports/kl-mediation-time.csv', index=False)
    print(results.groupby('method').median(numeric_only=True).T)

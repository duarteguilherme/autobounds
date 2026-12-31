"""Direct nonlinear SCIP stress tests of asymptotic multinomial KL and CP."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from math import prod
from time import perf_counter

import numpy as np
import pandas as pd
from pyscipopt import log, quicksum
from scipy.stats import chi2

from autobounds import Bounder, DAG
from autobounds.backends.scip import ScipBackend
from autobounds.workflows.projection import add_projection_constraints
from examples.five_level_mediation import mediation_data, natural_direct_effect
from examples.nonlinear_projection import design


def fixture(name):
    if name == 'five':
        graph, table = mediation_data()
        return graph, table.drop(columns='prob'), table.prob.to_numpy(float), {'M': 5}
    if name == 'triple':
        graph = DAG('X -> M, X -> N, X -> R, M -> Y, N -> Y, R -> Y')
        table = pd.DataFrame(product(range(2), repeat=5), columns=list('XMNRY'))
        def bern(x, p):
            return p if x else 1-p
        p = [.5*bern(m, .2+.55*x)*bern(n, .3+.4*x)*bern(r, .4+.2*x)
             *bern(y, .1+.6*((m+n+r) % 2)) for x, m, n, r, y in table.values]
        return graph, table, np.array(p), {}
    graph, table, p, _ = design(name)
    return graph, table, p, {}


def factors(problem, table, counts):
    """Check the Cartesian support before splitting log joint masses."""
    weights = Counter()
    for values, count in zip(table.values, counts):
        if not count:
            continue
        query = '&'.join(f'{node}={bit}' for node, bit in zip(table.columns, values))
        terms = problem.p(query)._event
        support = {tuple(names) for coefficient, names in terms if coefficient == 1}
        groups = [tuple(sorted(set(names))) for names in zip(*support)]
        if len(terms) != len(support) or not groups or set(product(*groups)) != support:
            raise ValueError('Nonrectangular cell')
        for group in groups:
            weights[group] += int(count)
    return weights


def attach_kl(solver, weights, counts):
    vars_by_name = {v.name: v for v in solver.getVars()}
    pos = counts[counts > 0]
    cutoff = chi2.isf(.05, len(counts)-1)/2
    terms = []
    for group, weight in weights.items():
        var = solver.addVar(lb=0, ub=1)
        solver.addCons(var == quicksum(vars_by_name[v] for v in group))
        terms.append(-weight*log(var))
    solver.addCons(quicksum(terms) <= cutoff - pos@np.log(pos/counts.sum()))
    return vars_by_name, cutoff


def solve(name, seed, use_kl, limit):
    graph, table, p, sizes = fixture(name)
    graph.order = list(table.columns)
    counts = np.random.default_rng(seed).multinomial(1000, p)
    start = perf_counter()
    problem = Bounder(graph, sizes)
    if use_kl:
        weights = factors(problem, table, counts)
        if problem.response_formulation == "marginal":
            # Register each marginal so the compiler builds its consistency table.
            from autobounds.Q import Query
            for group in weights:
                problem.add_assumption(Query([(1, [v]) for v in group]), "<=", 1)
    else:
        add_projection_constraints(problem, table.loc[table.index.repeat(counts)])
    if name == 'five':
        problem.set_estimand(natural_direct_effect(problem))
    elif name in ('frontdoor', 'napkin'):
        problem.set_ate('X', 'Y')
    else:
        problem.set_estimand(problem.p('Y(X=1)=1&Y(X=0)=0'))
    model = problem.write_program().compile()
    result = dict(case=name, seed=seed, method='KL' if use_kl else 'CP',
                  variables=len(model.variables), build=perf_counter()-start,
                  degree=max(r.expression.degree for r in model.constraints),
                  limit=limit)
    for key, sense in [('lo', 'minimize'), ('hi', 'maximize')]:
        solver = ScipBackend.build_model(model, sense)
        solver.hideOutput()
        if use_kl:
            lookup, c = attach_kl(solver, weights, counts)
        solver.setRealParam('limits/time', limit)
        solver.setRealParam('limits/memory', 1500.)
        solver.optimize()
        result[key+'_status'] = str(solver.getStatus())
        result[key+'_time'] = solver.getSolvingTime()
        result[key+'_nodes'] = solver.getNNodes()
        dual = solver.getDualbound()
        result[key] = dual if abs(dual) < 1e19 else np.nan
        result[key+'_primal'] = solver.getPrimalbound() if solver.getNSols() else np.nan
        if use_kl and solver.getNSols():
            pos = counts[counts > 0]
            loss = pos@np.log(pos/counts.sum())
            for group, weight in weights.items():
                mass = sum(solver.getVal(lookup[v]) for v in group)
                loss -= weight*np.log(mass) if mass > 0 else -np.inf
            result[key+'_excess'] = loss-c
        solver.freeProb()
    result['seconds'] = perf_counter()-start
    return result


def pair(task):
    name, seed, limit = task
    rows = []
    for use_kl in [bool(seed%2), not bool(seed%2)]:
        row = solve(name, seed, use_kl, limit)
        rows.append(row)
        print(name, seed, row['method'], row['lo_status'], row['hi_status'],
              round(row['seconds'], 3), flush=True)
    return rows


if __name__ == '__main__':
    names = ['benefit', 'frontdoor', 'napkin', 'parallel', 'five', 'triple']
    tasks = [(name, seed, .5) for seed in range(9000, 9005) for name in names]
    tasks += [(name, 9000, 5.) for name in names]
    with ProcessPoolExecutor(6) as pool:
        records = [row for rows in pool.map(pair, tasks) for row in rows]
    pd.DataFrame(records).to_csv('reports/kl-nonlinear-stress.csv', index=False)


def extended():
    """Check whether longer runs resolve the hard cases from the short pilot."""
    with ProcessPoolExecutor(4) as pool:
        jobs = [pool.submit(solve, case, 9000, kl, 30.)
                for case in ('triple', 'napkin') for kl in [False, True]]
        pd.DataFrame([job.result() for job in jobs]).to_csv(
            'reports/kl-extended.csv', index=False)

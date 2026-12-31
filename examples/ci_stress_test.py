"""Time-bounded paired solver probes for nonlinear models."""
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from time import perf_counter
from unittest.mock import patch

import numpy as np
import pandas as pd

from autobounds import DAG, causalProblem
from autobounds.backends.scip import ScipBackend
from autobounds.workflows.kl_subsampling import _bounds, _compile, _empirical
from examples.nonlinear_projection import design, sharp

LIMIT = .5
B = 39


def synthetic_iv(boundary):
    """Mixtures of never, compliant and always takers with a common risk difference."""
    if boundary:
        shares, risks, delta, n = [.60, .15, .25], [.3, .12, .55], -.12, 2861
    else:
        shares, risks, delta, n = [.20, .65, .15], [.3, .2, .45], .309, 293
    q = np.zeros((2, 2, 2))
    for z in range(2):
        for d, share, base in zip((0, z, 1), shares, risks):
            r = base + d*delta
            q[z, d] += share*np.array([1-r, r])
    return q.ravel()/2, n, delta


def iv_model(raw, homogeneous):
    graph = DAG('Z -> D, D -> Y, U -> D, U -> Y', unob='U')
    graph.order = list('ZDY')
    model = causalProblem(graph)
    model.read_data(raw=raw)
    model.add_assumption(model.p('D(Z=0)=1&D(Z=1)=0'))
    if homogeneous:
        ate = model.p('Y(D=1)=1')-model.p('Y(D=0)=1')
        for a, b in [(0, 0), (0, 1), (1, 1)]:
            s = f'D(Z=0)={a}&D(Z=1)={b}'
            model.add_constraint(model.p('Y(D=1)=1&'+s)-model.p('Y(D=0)=1&'+s)-ate*model.p(s))
    model.set_ate('D', 'Y')
    return model


def direct(model, likelihood, *args):
    """Avoid process startup and record certified outer endpoints separately."""
    bounds, gaps, statuses = [], [], []
    for sense in ('minimize', 'maximize'):
        s = ScipBackend.build_model(model, sense, likelihood)
        s.hideOutput()
        s.setRealParam('limits/time', LIMIT)
        s.optimize()
        d = s.getDualbound()
        statuses.append(str(s.getStatus()))
        bounds.append(d if abs(d)<1e19 else np.nan)
        gaps.append(abs(d-s.getPrimalbound()) if s.getNSols() else np.inf)
        s.freeProb()
    return dict(outer=bounds, status='/'.join(statuses), gap=sum(gaps))


def run(task):
    name, seed = task
    rng = np.random.default_rng(seed)
    if name.startswith('EMH'):
        p, n, truth = synthetic_iv(name.endswith('boundary'))
        counts = rng.multinomial(n, p)
        raw = pd.DataFrame(np.repeat(list(product(range(2), repeat=3)), counts, axis=0),
                           columns=list('ZDY'))
        problem = iv_model(raw, True)
    else:
        graph, table, p, truth = design(name)
        graph.order = list(table.columns)
        n = 1000
        counts = rng.multinomial(n, p)
        problem = causalProblem(graph)
        problem.read_data(raw=table.loc[table.index.repeat(counts)].reset_index(drop=True))
        problem.set_ate('X', 'Y')
    records = []
    for method in ('CP', 'KL', 'ordinary', 'repair'):
        start = perf_counter()
        extra = {}
        if method in ('CP','KL'):
            with patch('autobounds.workflows.projection._solve', direct):
                r = problem.solve(ci=True, ci_method='projection', projection_method=method.lower(),
                                  verbose_result=False, limits=(-1,1))
            ci, status = r['outer'], r['status']
            extra['gap'] = r['gap']
        elif method == 'repair':
            r = problem.solve(ci=True, ci_method='kl_subsampling', nsamples=B, seed=seed,
                              verbose_result=False, maxtime=LIMIT)
            ci, status = r['outer'], r['status']
            extra.update(draws=r['draws'], repaired=r.get('repaired_draws'),
                         failed=r.get('unresolved_draws'), anchor=r['full_sample']['status'])
        else:
            model, cells, paths, data, _ = _compile(problem, (-1,1))
            def point(x):
                return _bounds(model, _empirical(cells, paths, x), 'scip', LIMIT)
            full = point(data)
            ci, status = None, 'no anchor'
            if full is not None:
                m = int(n**.7)
                draws = np.random.default_rng(seed).multivariate_hypergeometric(data, m, B)
                valid = [v for x in draws if (v := point(x)) is not None]
                extra.update(draws=B, failed=B-len(valid))
                status = 'no draws'
                if valid:
                    q = np.quantile(np.array(valid)-full, [.975,.025], axis=0).diagonal()
                    ci = full-np.sqrt(m/(n-m))*q
                    status = 'returned'
        lo, hi = ci if ci is not None else (np.nan,np.nan)
        records.append(dict(case=name, seed=seed, method=method, seconds=perf_counter()-start,
                            truth=truth, lo=lo, hi=hi, status=status, **extra))
    print(name,seed,flush=True)
    return records


if __name__ == '__main__':
    jobs = [(name, seed) for seed in range(4410,4422)
            for name in ['frontdoor','napkin','EMH boundary','EMH interior']]
    with ProcessPoolExecutor(12) as pool:
        output = []
        for rows in pool.map(run, jobs):
            output.extend(rows)
            pd.DataFrame(output).to_csv('reports/ci-nonlinear-paired.csv', index=False)

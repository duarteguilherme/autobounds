"""Cross-check actual CP solve latency against the specialized factorial model."""
from itertools import product
from time import perf_counter

import numpy as np
import pandas as pd
from autobounds import DAG, causalProblem


def frames(k, data, trials):
    names = list('ABC'[:k])
    vertices = names+['Y']
    graph = DAG(', '.join([f'{v} -> Y' for v in names]+[f'U -> {v}' for v in vertices]),
                unob='U')
    graph.order = vertices
    table = np.array(list(product(range(2), repeat=k+1)))
    obs = pd.DataFrame(np.repeat(table, data, axis=0), columns=vertices)
    exp = pd.DataFrame(np.repeat(table, trials.ravel(), axis=0), columns=vertices)
    return graph, names, obs, exp


def benchmark():
    from examples.kl_paired_timing import counts_for, measure

    records = []
    for k in [2, 3]:
        for draw in range(3):
            obs, trials = counts_for(k, 'regular', 30300 if k == 2 else 30299, draw)
            graph, names, raw_obs, raw_experiment = frames(k, obs, trials)
            t = perf_counter()
            model = causalProblem(graph)
            model.read_data(raw=raw_obs)
            model.read_data(raw=raw_experiment, do=names)
            model.set_estimand(model.p('Y(A=1)=1'))
            mid = perf_counter()
            result = model.solve(ci=True, ci_method='projection', verbose_result=False,
                                 maxtime=15, solver="scip")
            end = perf_counter()
            cp = measure(k, obs, trials, False)
            kl = measure(k, obs, trials, True)
            assert result['status'] == 'converged', result
            diff = np.max(np.abs(np.array(result['outer'])-[cp['lo'], cp['hi']]))
            assert diff < 1e-6, diff
            records.append(dict(arms=2**k, draw=draw, cp_declare_ms=1000*(mid-t),
                                cp_solve_ms=1000*(end-mid), cp_difference=diff,
                                cp_reduced_ms=cp['total_ms'], kl_reduced_ms=kl['total_ms']))
            print(records[-1], flush=True)
            pd.DataFrame(records).to_csv('reports/kl-api-time.csv', index=False)


if __name__ == '__main__':
    benchmark()

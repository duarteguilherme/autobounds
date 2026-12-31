"""Wall time of the public API with default response and data formulations."""
from itertools import product
from time import perf_counter

import numpy as np
import pandas as pd
from autobounds import DAG, causalProblem
from examples.projection_comparison import designs, plugin, projection, recentered_scale


def problem_for(kind, counts):
    if kind == 'mediation':
        from examples.five_level_mediation import mediation_data, natural_direct_effect
        graph, table = mediation_data()
        problem = causalProblem(graph, {"M": 5})
        problem.read_data(raw=table.drop(columns='prob').loc[table.index.repeat(counts)].reset_index(drop=True))
        problem.set_estimand(natural_direct_effect(problem))
        return problem
    graph, columns = {
        'trial': ('X -> Y', 'XY'),
        'backdoor': ('W -> X, W -> Y, X -> Y', 'WXY'),
        'iv': ('Z -> X, X -> Y, U -> X, U -> Y', 'ZXY'),
    }[kind]
    raw = np.repeat(list(product(range(2), repeat=len(columns))), counts, axis=0)
    problem = causalProblem(DAG(graph, unob='U') if kind == 'iv' else DAG(graph))
    problem.read_data(raw=pd.DataFrame(raw, columns=list(columns)))
    problem.set_ate('X', 'Y')
    return problem


def reference_subsampling(kind, counts):
    """Reproduce the public replay seeds on the same ordered sample rows."""
    rows = np.repeat(np.arange(len(counts)), counts)
    samples = []
    for seed in range(49):
        state = np.random.default_rng(seed).integers(0, 2**32 - 1)
        draw = np.random.RandomState(state).choice(rows, 125, replace=False)
        samples.append(np.bincount(draw, minlength=len(counts)))
    point = plugin(kind, counts[None])[0]
    changes = plugin(kind, np.array(samples)) - point
    quantiles = np.nanquantile(changes, [.975, .025], axis=0).diagonal()
    return point - recentered_scale(1000, 125) / np.sqrt(1000) * quantiles


def audit(frame):
    """Compare numerical intervals against the count-based calculation."""
    for i, (name, kind, p, _) in enumerate(designs(1000)):
        counts = np.random.default_rng(20262231+i).multinomial(1000, p)
        for index in frame.index[frame.case == name]:
            method = frame.loc[index, 'method']
            ref = projection if method == 'projection' else reference_subsampling
            frame.loc[index, ['reference_lower', 'reference_upper']] = ref(kind, counts)
    return frame


def benchmark(cases=('balanced', 'rare outcome', 'adjusted', 'strong IV', 'IV ties', 'five levels'),
              output='reports/projection-timing.csv'):
    records = []
    for i, (name, kind, p, _) in enumerate(designs(1000)):
        if name not in cases:
            continue
        counts = np.random.default_rng(20262231+i).multinomial(1000, p)
        problem = problem_for(kind, counts)
        for method in ('projection', 'recentered_subsampling'):
            options = {} if method == 'projection' else dict(
                nsamples=49, rep_seeds=np.arange(49), ci_workers=4)
            start = perf_counter()
            result = problem.solve(ci=True, ci_method=method, verbose_result=False,
                                   theta=-1, maxtime=10, **options)
            seconds = perf_counter() - start
            if method == 'projection':
                bounds = result['outer']
                print(name, result['status'], bounds, projection(kind, counts), flush=True)
                np.testing.assert_allclose(bounds, projection(kind, counts), atol=2e-5)
            else:
                bounds = result['2.5% lb bounds'], result['97.5% ub bounds']
            records.append(dict(case=name, method=method, seconds=seconds,
                                lower=bounds[0], upper=bounds[1]))
            print(records[-1], flush=True)
    audit(pd.DataFrame(records)).to_csv(output, index=False)


if __name__ == '__main__':
    benchmark()

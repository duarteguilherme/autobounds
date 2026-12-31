"""Population risk difference for randomized Z with possible X-Y confounding."""
from decimal import Decimal
from hashlib import sha256
from importlib.metadata import version
from itertools import product
import json
from pathlib import Path
import platform
from time import perf_counter

import pandas as pd
from autobounds import Bounder, DAG

ROOT = Path(__file__).resolve().parent
CSV = ROOT / 'iv.csv'
EVENT = 'X(Z=0)=1&X(Z=1)=0'
OPTIONS = dict(verbose=False, maxtime=60, theta=-1)


def solve(name, data):
    start = perf_counter()
    edges = 'Z -> X, X -> Y, U -> X, U -> Y'
    if name == 'direct':
        edges += ', Z -> Y'
    event = EVENT if name == 'no_defiers' else None
    graph = DAG(edges, unob='U')
    domains = dict.fromkeys('ZXY', 2)
    complexity = graph.complexity(domains)
    complexity['components'] = {','.join(k): v for k, v in complexity['components'].items()}
    p = Bounder(graph, domains)
    if event:
        p.set_p_to_zero(p.p(event))
    p.load_data(summary=data.copy())
    p.add_prob_constraints()
    p.set_ate('X', 'Y')
    check = p.identify()
    print(name, check.status, p.last_formulation)
    program = p.write_program()
    program.run_scip(**OPTIONS)
    report = program.last_result.report(tolerance=1e-5)
    print(report)
    result = dict(
        scenario=name, edges=edges, latent='U', domains=domains,
        population='Population represented by the joint distribution in iv.csv',
        estimand='P(Y=1 | do(X=1)) - P(Y=1 | do(X=0))',
        zero_event=event, full_complexity=complexity,
        data_formulation=p.last_formulation, solver=OPTIONS, tolerance=1e-5,
        input=CSV.name, input_sha256=sha256(CSV.read_bytes()).hexdigest(),
        script_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
        python=platform.python_version(),
        versions={n: version(n) for n in ('autobounds', 'pyscipopt', 'pandas')},
        response_formulation="auto", max_parameters=1000000,
        treatment_by_z=uptake, identification=check.status, report=report, runtime_seconds=perf_counter()-start)
    (ROOT / (name + '.json')).write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    data = pd.read_csv(CSV, dtype={'prob': str})
    assert sorted(map(tuple, data[['Z','X','Y']].values)) == list(product(range(2), repeat=3))
    probs = list(map(Decimal, data.prob))
    assert min(probs) >= 0 and sum(probs) == 1
    data.prob = data.prob.astype(float)
    uptake = (data.groupby("Z")[["X", "prob"]].apply(lambda g: (g.X * g.prob).sum() / g.prob.sum()).tolist())
    print("Treatment probabilities by Z", uptake)
    for name in ('baseline', 'no_defiers', 'direct'):
        solve(name, data)

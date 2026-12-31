"""Paired longer solver budgets on the first two seeds of each hard case."""
from concurrent.futures import ProcessPoolExecutor
import pandas as pd
import examples.ci_stress_test as bench


def run(job):
    bench.LIMIT = 5.
    return bench.run(job)


if __name__ == '__main__':
    jobs = [(name, seed) for seed in [4410,4411]
            for name in ['EMH boundary','EMH interior','napkin','frontdoor']]
    with ProcessPoolExecutor(8) as pool:
        data = [r for group in pool.map(run, jobs) for r in group]
    pd.DataFrame(data).to_csv('reports/ci-extended.csv', index=False)

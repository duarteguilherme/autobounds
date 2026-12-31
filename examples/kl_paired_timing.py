"""Serial timing, on identical counts, of pooled risks and distinct factorial arms."""
from time import perf_counter

import clarabel as cb
import numpy as np
import pandas as pd
from scipy import sparse as sp
from scipy.optimize import brentq
from scipy.special import kl_div
from scipy.stats import chi2

from autobounds.workflows.projection import clopper_pearson
from examples.kl_distinct_arms import design
from examples.kl_factorial_scale import build


def pooled_interval(successes, n, use_kl, cutoff):
    if not use_kl:
        return tuple(float(v) for v in clopper_pearson(successes, n, 1))

    def score(x):
        return kl_div(successes, n*x)+kl_div(n-successes, n*(1-x))-cutoff

    mean = successes/n
    lo = brentq(score, 0., mean) if successes else 0.
    hi = brentq(score, mean, 1.) if successes < n else 1.
    return lo, hi


def pooled():
    rng = np.random.default_rng(721)
    cutoff = chi2.isf(.05, 1)/2
    results = []
    for m in (1, 4, 16, 64, 256, 1024):
        samples = rng.binomial(100, .013, size=(1000, m))
        for kl in (False, True):
            times = []
            for counts in samples:
                start = perf_counter()
                pooled_interval(int(counts.sum()), m*100, kl, cutoff)
                times.append((perf_counter()-start)*1e6)
            results.append(dict(studies=m, n=100*m, method='KL' if kl else 'CP',
                                median_us=np.median(times), p95_us=np.percentile(times, 95)))
    pd.DataFrame(results).to_csv('reports/kl-pooled-time.csv', index=False)


def measure(k, obs, trials, kl):
    start = perf_counter()
    c, mat, rhs, cones = build(k, obs, trials, kl)
    zero = sp.csc_matrix((len(c), len(c)))
    settings = cb.DefaultSettings()
    settings.verbose = False
    settings.max_threads = 1
    settings.time_limit = 10.
    row = dict(method='KL' if kl else 'CP', variables=len(c), nnz=mat.nnz,
               build_ms=1000*(perf_counter()-start))
    setup = solve = retry = 0.
    attempts = 0
    for s, endpoint in [(1, 'lo'), (-1, 'hi')]:
        for scale in [1., 10., .1, 100.]:
            t = perf_counter()
            solver = cb.DefaultSolver(zero, s*scale*c, mat, rhs, cones, settings)
            mid = perf_counter()
            result = solver.solve()
            end = perf_counter()
            setup += mid-t
            solve += end-mid
            if scale != 1.:
                retry += end-t
                attempts += 1
            if str(result.status) in ('Solved', 'AlmostSolved'):
                break
        row[endpoint+'_status'] = str(result.status)
        row[endpoint] = s*result.obj_val_dual/scale
        row[endpoint+'_primal'] = s*result.obj_val/scale
    row.update(total_ms=1000*(perf_counter()-start), setup_ms=1000*setup,
               solve_ms=1000*solve, retry_ms=1000*retry, retries=attempts)
    return row


def counts_for(k, kind, seed, draw):
    a = 2**k
    obs, risks = design(k, kind)
    rng = np.random.default_rng(seed)
    trials = rng.binomial(100, risks, (100, a))[draw]
    data = rng.multinomial(100*a, obs, size=100)[draw]
    return data, np.c_[100-trials, trials]


def paired():
    results = []
    jobs = []
    for k in (2, 4, 6, 8):
        for kind in ('regular', 'rare', 'binding', 'sparse'):
            if kind == 'sparse' and k < 8:
                continue
            seed = 30300+10*len(jobs)
            jobs.append((k, kind, seed))
    for kl in [True, False]:
        measure(2, *counts_for(2, 'regular', 30300, 0), kl)
    for k, kind, seed in jobs:
        for j in range(40):
            # Four evenly spaced draws from each of the ten original batches.
            batch, draw = seed+j//4, 25*(j % 4)
            data, trials = counts_for(k, kind, batch, draw)
            for kl in (bool(j % 2), not bool(j % 2)):
                results.append(dict(arms=2**k, case=kind, seed=batch, draw=draw,
                                    **measure(k, data, trials, kl)))
        print(k, kind, flush=True)
    pd.DataFrame(results).to_csv('reports/kl-paired-time.csv', index=False)
    reruns = []
    for rec in pd.read_csv('reports/kl-distinct-misses.csv').itertuples():
        k = int(np.log2(rec.arms))
        data, trials = counts_for(k, rec.case, rec.seed, rec.draw)
        reruns.append(dict(arms=rec.arms, seed=rec.seed, draw=rec.draw,
                           **measure(k, data, trials, True)))
    pd.DataFrame(reruns).to_csv('reports/kl-retry-time.csv', index=False)


if __name__ == '__main__':
    pooled()
    paired()

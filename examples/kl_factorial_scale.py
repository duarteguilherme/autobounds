"""Exact marginal LP/cone construction for a fully confounded factorial design."""
from time import perf_counter

import clarabel as cb
import numpy as np
import pandas as pd
from scipy import sparse as sp
from scipy.stats import chi2

from autobounds.workflows.projection import clopper_pearson


def build(k, obs, trials, use_kl, dense=False):
    """Variables are observed masses o, experimental risks h, contributions r."""
    a = 2**k
    b = a//2
    d = 3*a+b+int(not dense)
    eye = sp.eye(d, format='csr')
    o, h, r = eye[:2*a], eye[2*a:3*a], eye[3*a:3*a+b]
    total = sp.csr_matrix(np.ones((1, 2*a))) @ o
    ones = sp.csr_matrix(np.ones((a, 1))) @ (total if dense else eye[-1:])
    equalities = [total] if dense else [total, eye[-1:]]
    neq = len(equalities)
    # Eliminate the latent response table. For each b, split h[1,b]
    # into success mass within B=b and success mass outside B=b.
    pb = o[:a:2]+o[1:a:2]+o[a::2]+o[a+1::2]
    rows = [*equalities, -o, o[1:a:2]-h[:b], h[:b]+o[:a:2]-ones[:b],
            o[a+1::2]-r, r+o[a::2]-pb, r-h[b:], h[b:]-r+pb-ones[:b]]
    c = np.r_[np.zeros(3*a), np.ones(b), np.zeros(d-3*a-b)]
    df = 3*a-1
    if not use_kl:
        def add(parent, child, n, successes):
            lo, hi = clopper_pearson(successes, n, df)
            rows.extend([sp.diags(lo)@parent-child, child-sp.diags(hi)@parent])
        add(ones, h, trials.sum(axis=1), trials[:, 1])
        block, sample = o, obs
        while len(sample) > 1:
            parent = block[::2]+block[1::2]
            n = sample[::2]+sample[1::2]
            add(parent, block[1::2], n, sample[1::2])
            block, sample = parent, n
        mat = sp.vstack(rows, format='csc')
        return c, mat, np.r_[np.ones(neq), np.zeros(mat.shape[0]-neq)], [
            cb.ZeroConeT(neq), cb.NonnegativeConeT(mat.shape[0]-neq)]
    # Use constants for 1-h in the exponential cones to avoid dense rows.
    counts = np.r_[obs, trials[:, 0], trials[:, 1]]
    n = np.r_[np.full(len(obs), obs.sum()), np.tile(trials.sum(axis=1), 2)]
    keep = counts > 0
    maps = sp.vstack([o, -h, h], format='csr')[keep]
    offsets = np.r_[np.zeros(2*a), np.ones(a), np.zeros(a)][keep]
    m = int(keep.sum())
    mat = sp.vstack(rows)
    linear = sp.block_diag((mat, sp.csr_matrix(n[keep]/counts.sum())), format='csr')
    exp = sp.bmat([[None, sp.eye(m)], [sp.csr_matrix((m, d)), None], [-maps, None]],
                  format='csr')
    order = np.arange(m*3).reshape(3, m).T.ravel()
    rhs = np.r_[np.ones(neq), np.zeros(mat.shape[0]-neq), chi2.isf(.05, df)/(2*counts.sum()),
                np.r_[np.zeros(m), counts[keep]/n[keep], offsets][order]]
    cones = [cb.ZeroConeT(neq), cb.NonnegativeConeT(mat.shape[0]+1-neq)]
    return np.r_[c, np.zeros(m)], sp.vstack([linear, exp[order]], format='csc'), rhs, (
        cones+[cb.ExponentialConeT() for _ in range(m)])


def solve(k, obs, trials, use_kl, dense=False):
    start = perf_counter()
    c, mat, rhs, cones = build(k, obs, trials, use_kl, dense)
    settings = cb.DefaultSettings()
    settings.verbose = False
    settings.max_threads = 1
    settings.time_limit = 10.
    result = dict(factors=k, arms=2**k, method='KL' if use_kl else 'CP',
                  variables=len(c), nonzeros=mat.nnz, build=perf_counter()-start)
    for s, side in [(1, 'lo'), (-1, 'hi')]:
        solver = cb.DefaultSolver(sp.csc_matrix((len(c), len(c))), s*c, mat, rhs, cones, settings)
        res = solver.solve()
        result[side+'_status'] = str(res.status)
        result[side] = s*res.obj_val_dual
        result[side+'_primal'] = s*res.obj_val
    result['seconds'] = perf_counter()-start
    return result


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--dense', action='store_true')
    dense = parser.parse_args().dense
    path = 'reports/kl-factorial-scale.csv' if dense else 'reports/kl-factorial-sparse.csv'
    records = []
    for k in ((2, 3, 5, 7, 8, 9) if dense else (2, 3, 5, 7, 8, 9, 10, 12)):
        for seed in range(3):
            rng = np.random.default_rng(320+k+seed)
            a = 2**k
            probs = np.r_[np.full(a//2, .2), np.full(a//2, .7)]
            obs = rng.multinomial(100*a, np.c_[1-probs, probs].ravel()/a)
            y = rng.binomial(100, probs)
            for use_kl in [bool(seed%2), not bool(seed%2)]:
                r = solve(k, obs, np.c_[100-y, y], use_kl, dense)
                records.append(dict(seed=seed, **r))
                print(k, seed, r['method'], round(r['seconds'], 3), r['lo_status'],
                      r['hi_status'], flush=True)
        pd.DataFrame(records).to_csv(path, index=False)

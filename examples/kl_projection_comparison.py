"""Paired finite-sample projection benchmark. Requires SciPy and Clarabel."""
from itertools import product
from time import perf_counter
import warnings

import clarabel as cb
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import brentq, linprog, OptimizeWarning
from scipy.special import kl_div

from autobounds.workflows.projection import clopper_pearson
from examples.projection_comparison import A, C, X0, X1, Y0, Y1


def cutoff(d, alpha=.05):
    """Invert the Chernoff bound for a product of independent multinomials."""
    return brentq(lambda x: x-d-d*np.log(x/d)+np.log(alpha), d, 100*d)


def designs():
    def binary(y):
        return np.stack([1-y, y]).astype(float)

    def bern(p):
        return np.array([1-p, p])

    for label, a, b in [('trial', .25, .65), ('rare', 0., .002)]:
        yield label, [binary(Y0[:4]), binary(Y1[:4])], C[:4], [500]*2, [bern(a), bern(b)]
    compliant = ((X0 == 0) & (X1 == 1))*bern(.2)[Y0]*bern(.7)[Y1]
    face = ((X0 == 0) & (Y0 == 0)) | ((X1 == 0) & (Y0 == 1))
    maps = list(A.reshape(2, 4, 16))
    for label, q in [('IV', .8*compliant+.2/16), ('IV face', face/face.sum())]:
        yield label, maps, C, [500]*2, [m@q for m in maps]

    types = np.array(list(product(range(2), repeat=6)))
    a, b = types[:, :2].T
    y = types[np.arange(64), 2+2*a+b]
    obs = np.eye(8)[4*a+2*b+y].T
    arms = [binary(col) for col in types[:, 2:].T]
    target = types[np.arange(64), 4+b]
    # Same population as examples/factorial_projection.py.
    probs = np.zeros(8)
    for u, i, j, k in product(range(2), repeat=4):
        risk = .05+.45*i+.15*j+.25*u
        probs[4*i+2*j+k] += .5*bern(.2+.6*u)[i]*bern(.05+.1*u)[j]*bern(risk)[k]
    risks = [bern(.175+.45*i+.15*j) for i, j in product(range(2), repeat=2)]
    yield 'observational', [obs], target, [2000], [probs]
    yield 'factorial', arms, target, [500, 600, 700, 800], risks
    yield 'fusion', [obs]+arms, target, [2000, 500, 600, 700, 800], [probs]+risks


def cp_rows(maps, samples):
    """Binary conditional tree constraints within each table."""
    parent, child, total, k = [], [], [], []
    for mat, sample in zip(maps, samples):
        groups = 1
        while groups < len(sample):
            pairs = mat.reshape(groups, 2, -1, mat.shape[1]).sum(axis=2)
            counts = sample.reshape(groups, 2, -1).sum(axis=2)
            parent.extend(pairs.sum(axis=1))
            child.extend(pairs[:, 1])
            total.extend(counts.sum(axis=1))
            k.extend(counts[:, 1])
            groups *= 2
    lo, hi = clopper_pearson(np.array(k), np.array(total), len(k))
    return np.vstack([lo[:, None]*parent-child, child-hi[:, None]*parent])


def cone_solve(target, rows, rhs, cones):
    rows = sparse.csc_matrix(rows)
    zero = sparse.csc_matrix((len(target), len(target)))
    settings = cb.DefaultSettings()
    settings.verbose = False
    settings.max_threads = 1
    bounds = []
    for sign in [1, -1]:
        res = cb.DefaultSolver(zero, sign*target, rows, rhs, cones, settings).solve()
        if str(res.status) not in ('Solved', 'AlmostSolved'):
            return np.full(2, np.nan)
        bounds.append(sign*res.obj_val_dual)
    return np.array(bounds)


def cp_direct(maps, samples, target):
    d = len(target)
    rows = np.vstack([np.ones(d), -np.eye(d), cp_rows(maps, samples)])
    return cone_solve(target, rows, np.r_[1., np.zeros(len(rows)-1)],
                      [cb.ZeroConeT(1), cb.NonnegativeConeT(len(rows)-1)])


def kl_direct(maps, samples, target, threshold):
    """For positive empirical cells use (-t_i, phat_i, p_i) in the exp cone."""
    counts = np.concatenate(samples)
    keep = counts > 0
    n = np.concatenate([np.full(len(s), s.sum()) for s in samples])[keep]
    d, m = len(target), len(n)
    rows = np.zeros((2+d+3*m, d+m))
    rhs = np.zeros(len(rows))
    rows[0, :d] = 1
    rhs[0] = 1
    rows[1:d+1, :d] = -np.eye(d)
    rows[d+1, d:] = n/counts.sum()
    rhs[d+1] = threshold/counts.sum()
    rows[d+2::3, d:] = np.eye(m)
    rhs[d+3::3] = counts[keep]/n
    rows[d+4::3, :d] = -np.vstack(maps)[keep]
    cones = [cb.ZeroConeT(1), cb.NonnegativeConeT(d+1)]+[cb.ExponentialConeT() for _ in n]
    return cone_solve(np.r_[target, np.zeros(m)], rows, rhs, cones)


def lp(c, eq, rhs, a=None, b=None):
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', category=OptimizeWarning, message='Unrecognized options.*')
        result = linprog(c, A_eq=eq, b_eq=rhs, A_ub=a, b_ub=b, method='highs',
                         options={'threads': 1})
    if not result.success:
        raise RuntimeError(result.message)
    return result


def population(maps, probabilities, target):
    return np.array([s*lp(s*target, np.vstack(maps), np.concatenate(probabilities)).fun
                     for s in [1, -1]])


def cp_lp(maps, samples, target):
    rows = cp_rows(maps, samples)
    return np.array([s*lp(s*target, np.ones((1, len(target))), [1.], rows, np.zeros(len(rows))).fun
                     for s in [1, -1]])


def kl_cuts(maps, samples, target, threshold, tol=1e-4, cap=40):
    """Separable supporting lines for k log(k/u) + u - k with u = n*p."""
    k = np.concatenate(samples)
    mat = np.vstack([s.sum()*m for m, s in zip(maps, samples)])
    d, m = len(target), len(k)
    eq = np.r_[np.ones(d), np.zeros(m)][None]
    a = [np.r_[np.zeros(d), np.ones(m)]]
    b = [threshold]

    def cut(u, mask):
        # Evaluate only at positive arguments. Zero observations have linear cost.
        point = np.maximum(u[mask], 1e-10)
        slope = 1-k[mask]/point
        a.extend(np.c_[slope[:, None]*mat[mask], -np.eye(m)[mask]])
        b.extend(slope*point-kl_div(k[mask], point))

    for delta in [-1., 1.]:
        cut(np.maximum(.1, k+delta*np.sqrt(k+1)), np.ones(m, dtype=bool))
    bounds, solves, errors = [], 0, []
    for sign in [1, -1]:
        for step in range(cap):
            r = lp(np.r_[sign*target, np.zeros(m)], eq, [1.], a, b)
            solves += 1
            u = np.maximum(0, mat@r.x[:d])
            error = kl_div(k, u)-r.x[d:]
            if error.sum() <= tol:
                break
            cut(np.maximum(u, (.25**(step+1))*k*np.equal(u, 0)), error > tol/(2*m))
        bounds.append(sign*r.fun)
        errors.append(kl_div(k, u).sum()-threshold)
    return np.array(bounds), solves, max(errors)


def benchmark(reps=1000, checks=30):
    summary = []
    audit = []
    for i, (name, maps, target, sizes, probabilities) in enumerate(designs()):
        rng = np.random.default_rng(240101+i)
        truth = population(maps, probabilities, target)
        threshold = cutoff(sum(len(m)-1 for m in maps))
        records = []
        for j in range(reps):
            samples = [rng.multinomial(n, p) for n, p in zip(sizes, probabilities)]
            direct = {}
            methods = ['CP', 'KL'] if j % 2 else ['KL', 'CP']
            for method in methods:
                start = perf_counter()
                if method == 'CP':
                    bounds = cp_direct(maps, samples, target)
                else:
                    bounds = kl_direct(maps, samples, target, threshold)
                ms = 1000*(perf_counter()-start)
                direct[method] = bounds
                valid = np.isfinite(bounds).all() and bounds[0] <= bounds[1]+1e-6
                covers = valid and bounds[0] <= truth[0]+1e-6 and bounds[1] >= truth[1]-1e-6
                records.append(dict(method=method, ms=ms, valid=valid, covers=covers,
                                    width=bounds[1]-bounds[0] if valid else np.nan))
            if j < checks:
                start = perf_counter()
                cp = cp_lp(maps, samples, target)
                cp_ms = (perf_counter()-start)*1000
                start = perf_counter()
                kl, solves, error = kl_cuts(maps, samples, target, threshold)
                kl_ms = (perf_counter()-start)*1000
                audit.append(dict(case=name, trial=j, cp_ms=cp_ms, kl_ms=kl_ms,
                                  lp_solves=solves, kl_excess=error,
                                  cp_diff=max(abs(cp-direct['CP'])),
                                  kl_diff=max(abs(kl-direct['KL']))))
        frame = pd.DataFrame(records)
        for method, group in frame.groupby('method'):
            summary.append(dict(case=name, method=method, n=sum(sizes), reps=reps,
                                truth_lo=truth[0], truth_hi=truth[1], kl_cutoff=threshold,
                                returned=group.valid.mean(), coverage=group.covers.mean(),
                                width=group.width.mean(), median_ms=group.ms.median(),
                                mean_ms=group.ms.mean()))
        print(name, summary[-1], flush=True)
    pd.DataFrame(summary).to_csv('reports/kl-projection.csv', index=False)
    pd.DataFrame(audit).to_csv('reports/kl-cuts.csv', index=False)


if __name__ == '__main__':
    benchmark()

"""Paired Monte Carlo comparison for binary ATEs. See docs/projection.md."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from time import perf_counter
import warnings

import numpy as np
import pandas as pd
from scipy.optimize import linprog, OptimizeWarning
from scipy.spatial import ConvexHull

from autobounds.workflows.projection import clopper_pearson
from autobounds.workflows.subsampling import recentered_scale


# Columns are deterministic (X0,X1,Y0,Y1) response types.
X0, X1, Y0, Y1 = np.array(list(product(range(2), repeat=4))).T
A = np.zeros((2, 2, 2, 16))
for z, x in enumerate((X0, X1)):
    A[z, x, np.where(x, Y1, Y0), np.arange(16)] = 1
C = Y1 - Y0
# Enumerate facets once. Drop one redundant cell per instrument arm.
FACETS = np.unique(ConvexHull(np.c_[A.reshape(2, 4, 16)[:, :3].reshape(6, 16).T,
                                   C]).equations.round(12), axis=0)
PARENT = np.vstack([np.ones((2, 16)), A.sum(axis=2).reshape(4, 16)])
CHILD = np.vstack([A[:, 1].sum(axis=1), A[:, :, 1].reshape(4, 16)])


def lp(eq, rhs, ub=None):
    results = []
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=OptimizeWarning, message="Unrecognized options.*")
        for sign in (1, -1):
            res = linprog(sign * C, A_eq=eq, b_eq=rhs, A_ub=ub,
                          b_ub=None if ub is None else np.zeros(len(ub)),
                          method="highs", options={"threads": 1})
            if res.status == 2:
                return np.full(2, np.nan)
            if not res.success:
                raise RuntimeError(res.message)
            results.append(sign * res.fun)
    return np.array(results)


def iv_bounds(counts):
    cells = counts.reshape(-1, 2, 4)
    totals = cells.sum(axis=2, keepdims=True)
    p = cells / np.maximum(totals, 1)
    a, s, h = FACETS[:, :-2], FACETS[:, -2], FACETS[:, -1]
    rhs = -(p[:, :, :3].reshape(-1, 6) @ a.T + h)
    bounds = np.column_stack([(rhs[:, s < 0] / s[s < 0]).max(axis=1),
                              (rhs[:, s > 0] / s[s > 0]).min(axis=1)])
    bounds[(rhs[:, s == 0] < -1e-9).any(axis=1)] = np.nan
    missing = (totals == 0).any(axis=(1, 2))
    error = p[missing, :, 1:3].sum(axis=(1, 2))
    bounds[missing] = np.column_stack([-error, 1 - error])
    return bounds


def contrast(lo, hi, wlo, whi):
    low = lo[..., 1] - hi[..., 0]
    high = hi[..., 1] - lo[..., 0]
    def mix(v, w):
        return v[..., 0] * (1 - w) + v[..., 1] * w
    return np.stack([np.minimum(mix(low, wlo), mix(low, whi)),
                     np.maximum(mix(high, wlo), mix(high, whi))], axis=-1)


def mediation_bounds(counts):
    """Sharp direct effect via minimum forced overlap at a common mediator."""
    cells = counts.reshape(-1, 2, 5, 2)
    totals = cells.sum(axis=(2, 3))
    p = cells / np.where(totals > 0, totals, 1)[:, :, None, None]
    base = p[:, 0, :, 1].sum(axis=1)
    forced = np.maximum(0, (p[:, 0].sum(axis=2)[:, :, None] + p[:, 1] - 1).max(axis=1))
    lower = forced[:, 1] - base
    lower[totals[:, 0] == 0] = -1
    return np.column_stack([lower, 1 - forced[:, 0] - base])


def mediation_projection(counts):
    """Optimize over two 5 by 2 tables and one forced-overlap epigraph."""
    cells = counts.reshape(2, 5, 2)
    margins = cells.sum(axis=2)
    # M=0,...,3 get individual intervals. The simplex determines M=4.
    successes = np.r_[margins[:, :4].ravel(), cells[:, :, 1].ravel()]
    totals = np.r_[margins.sum(axis=1).repeat(4), margins.ravel()]
    lo, hi = clopper_pearson(successes, totals, 19)
    unit = np.eye(21)[:20].reshape(2, 5, 2, 21)
    mass = unit.sum(axis=2)
    parent = mass.sum(axis=1)
    denom = np.vstack([parent.repeat(4, axis=0), mass.reshape(10, 21)])
    numer = np.vstack([mass[:, :4].reshape(8, 21), unit[:, :, 1].reshape(10, 21)])
    constraints = np.vstack([numer - hi[:, None]*denom, lo[:, None]*denom - numer])
    base = unit[0, :, 1].sum(axis=0)
    overlap = np.eye(21)[-1]
    bounds = []
    for y in (1, 0):
        ub = np.vstack([constraints, mass[0] + unit[1, :, y] - overlap])
        res = linprog(overlap + (1-2*y)*base, A_ub=ub, b_ub=np.r_[np.zeros(36), np.ones(5)],
                      A_eq=parent, b_eq=np.ones(2), method="highs", options={"threads": 1})
        if not res.success:
            raise RuntimeError(res.message)
        bounds.append(res.fun if y else 1-res.fun)
    return np.array(bounds)


def plugin(kind, counts):
    if kind == "mediation":
        return mediation_bounds(counts)
    if kind == "iv":
        return iv_bounds(counts)
    cells = counts.reshape(-1, 2, 2)
    totals = cells.sum(axis=-1)
    lo = cells[..., 1] / np.maximum(1, totals)
    hi = lo + (totals == 0)
    if kind == "trial":
        return np.column_stack([lo[:, 1] - hi[:, 0], hi[:, 1] - lo[:, 0]])
    w = counts[:, 4:].sum(axis=1) / counts.sum(axis=1)
    return contrast(lo.reshape(-1, 2, 2), hi.reshape(-1, 2, 2), w, w)


def projection(kind, counts):
    if kind == "mediation":
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=OptimizeWarning, message="Unrecognized options.*")
            return mediation_projection(counts)
    levels = [counts.reshape(i, 2, -1).sum(axis=2) for i in (1, 2, 4)
              if i < len(counts)]
    rows = np.vstack(levels)
    lo, hi = clopper_pearson(rows[:, 1], rows.sum(axis=1), len(rows))
    if kind == "trial":
        return np.array([lo[2] - hi[1], hi[2] - lo[1]])
    if kind == "backdoor":
        return contrast(lo[3:].reshape(2, 2), hi[3:].reshape(2, 2), lo[0], hi[0])
    # Instrument prevalence is free and does not enter the ATE.
    return lp(np.ones((1, 16)), [1], np.vstack([CHILD - hi[1:, None] * PARENT,
                                                lo[1:, None] * PARENT - CHILD]))


def designs(n):
    def bern(p):
        return np.array([1-p, p])
    def trial(x, a, b):
        return (bern(x)[:, None] * [bern(a), bern(b)]).ravel()
    for name, x, a, b in [('balanced', .5, .25, .65), ('rare outcome', .5, 0, 2/n),
                          ('rare arm', 1/n, .25, .65), ('absent arm', 0, .25, .65)]:
        yield name, 'trial', trial(x, a, b), np.array([-a, 1-a] if x == 0 else [b-a]*2)
    for name, e in [('adjusted', .25), ('weak overlap', 2/n)]:
        yield name, 'backdoor', .5*np.r_[trial(e, .1, .3), trial(1-e, .7, .9)], np.array([.2]*2)
    uniform = np.ones(16)/16
    complier = ((X0 == 0) & (X1 == 1)) * bern(.2)[Y0] * bern(.7)[Y1]
    face = ((X0 == 0) & (Y0 == 0)) | ((X1 == 0) & (Y0 == 1))
    face = face / face.sum()
    for name, q in [('strong IV', .8*complier+.2*uniform), ('IV ties', uniform),
                    ('IV near face', .99*face+.01*uniform), ('IV face', face),
                    ('no uptake', (X0+X1 == 0)/4)]:
        p = A.reshape(8, 16) @ q
        yield name, 'iv', p/2, lp(A.reshape(8, 16), p)


    for name, weights in [('five levels', [.2]*5), ('dominant mediator', [.96]+[.01]*4)]:
        p = np.array(weights)[None, :, None] * np.array([[.75, .25], [.25, .75]])[:, None, :]/2
        yield name, 'mediation', p.ravel(), mediation_bounds(p)[0]


def run(args):
    n, reps, draws, seed, design = args
    name, kind, p, truth = design
    rng = np.random.default_rng(seed)
    b = int(n**.7)
    scale = recentered_scale(n, b)/np.sqrt(n)
    records = []
    for counts in rng.multinomial(n, p, size=reps):
        start = perf_counter()
        projected = projection(kind, counts)
        elapsed = perf_counter() - start
        records.append(('projection', *projected, elapsed, np.nan))
        start = perf_counter()
        point = plugin(kind, counts[None])[0]
        ci = np.full(2, np.nan)
        discard = np.nan
        if np.isfinite(point).all():
            subs = plugin(kind, rng.multivariate_hypergeometric(counts, b, size=draws))
            valid = np.isfinite(subs).all(axis=1)
            discard = 1-valid.mean()
            if valid.any():
                ci = point - scale*np.quantile(subs[valid]-point, [.975, .025], axis=0).diagonal()
        records.append(('subsampling', *ci, perf_counter()-start, discard))
    out = []
    for method, df in pd.DataFrame(records, columns=['method','lo','hi','time','discard']).groupby('method'):
        usable = df.lo <= df.hi + 1e-8
        covers = usable & (df.lo <= truth[0]+1e-8) & (df.hi >= truth[1]-1e-8)
        out.append(dict(case=name, n=n, method=method, reps=reps, draws=draws, b=b,
                        lower=truth[0], upper=truth[1], coverage=covers.mean(),
                        returned=usable.mean(), conditional=covers[usable].mean(),
                        width=(df.hi-df.lo)[usable].mean(), discarded=df.discard.mean(),
                        mean_ms=df.time.mean()*1000, median_ms=df.time.median()*1000))
    return out


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--reps', type=int, default=2000)
    parser.add_argument('--draws', type=int, default=499)
    parser.add_argument('--workers', type=int, default=4)
    opts = parser.parse_args()
    tasks = [(n, opts.reps, opts.draws, 20261231+n+i, case)
             for n in (100, 1000) for i, case in enumerate(designs(n))]
    with ProcessPoolExecutor(opts.workers) as pool:
        pd.DataFrame([row for pair in pool.map(run, tasks) for row in pair]).to_csv(
            'reports/projection-comparison.csv', index=False, float_format='%.8g')

"""Four-way comparison of simultaneous confidence regions for discrete data."""
from decimal import Decimal, localcontext
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.stats import binom, chi2
from scipy.special import kl_div

from autobounds.workflows.projection import clopper_pearson
from examples.kl_projection_comparison import (
    cp_direct, cutoff, designs, kl_direct, population,
)


def certify_moments(max_n=2000):
    """Upper-bound E exp(n KL/2) uniformly over p for every n through max_n.

    Work with upper bounds on matrix entries in units of 1/10000. Positive
    test vectors are generated numerically, but checked using integers.
    See docs/kl-calibration.md for the argument and rounding bounds.
    """
    if not 1 <= max_n <= 2000:
        raise ValueError("Certificate limited to 1..2000 trials")
    scale = 10**13
    unit = 10000
    with localcontext() as ctx:
        ctx.prec = 40
        logs = np.array([0]+[int(Decimal(j).ln()*scale) for j in range(1, max_n+1)],
                        dtype=np.int64)
        # Strict lower bounds for twice the log of each candidate majorant.
        grid = np.array([int(2*(Decimal(j)/unit).ln()*scale)-2
                         for j in range(1, 2*unit+1)], dtype=np.int64)
    fact = np.cumsum(logs)

    def choose(n, k):
        return fact[n]-fact[k]-fact[n-k]

    bounds = [1.]
    for n in range(1, max_n+1):
        m = n//2
        k = np.arange(n+1, dtype=np.int64)
        twice_log = (2*choose(n, k) + k*logs[k] + (n-k)*logs[n-k] - n*logs[n]
                     - choose(m, k//2) - choose(n-m, (k+1)//2))
        c = 1+np.searchsorted(grid, twice_log+32*n)
        if c.max() > 2*unit:
            raise ArithmeticError("Log grid exhausted")
        a, b = c[::2], c[1::2]

        def apply(x):
            if n % 2:
                y = np.r_[a*x, 0]+np.r_[0, b*x]
                return a*y[:-1]+b*y[1:]
            return 2*a*x + np.r_[b*x[1:], 0] + np.r_[0, b*x[:-1]]

        v = np.ones(m+1)
        for _ in range(18):
            v = apply(v)
            v /= v.max()
        x = np.ceil(10**6*v).astype(np.int64)
        if not (0 < x.min() <= x.max() <= 10**6):
            raise ArithmeticError("Invalid comparison vector")
        limit = 14800 if n in (500, 600, 700, 800, 2000) else 15400
        rhs = (limit**2 if n % 2 else 2*limit)*x
        if np.any(apply(x) > rhs):
            raise ArithmeticError(f"Moment bound failed at n={n}")
        bounds.append(limit/unit)
    return np.array(bounds)


def thresholds(maps, sizes, moments, alpha=.05):
    d = sum(len(m)-1 for m in maps)
    # One split per source has fixed sample size. Every subsequent split
    # has a random parent count between zero and the source size.
    log_mgf = sum(np.log(moments[n])+(len(m)-2)*np.log(moments[:n+1].max())
                  for m, n in zip(maps, sizes))
    return {'CP': None, 'Agrawal': cutoff(d, alpha), 'Wilks': chi2.isf(alpha, d)/2,
            'half-moment': 2*(log_mgf-np.log(alpha))}


def compare(reps=1000):
    start = perf_counter()
    moments = certify_moments()
    print('Certificate seconds', perf_counter()-start, flush=True)
    records = []
    for i, (name, maps, target, sizes, probabilities) in enumerate(designs()):
        rng = np.random.default_rng(240101+i)
        truth = population(maps, probabilities, target)
        limits = thresholds(maps, sizes, moments)
        for j in range(reps):
            samples = [rng.multinomial(n, p) for n, p in zip(sizes, probabilities)]
            order = list(limits)
            for method in order[j % 4:]+order[:j % 4]:
                start = perf_counter()
                if method == 'CP':
                    bounds = cp_direct(maps, samples, target)
                else:
                    bounds = kl_direct(maps, samples, target, limits[method])
                ms = 1000*(perf_counter()-start)
                valid = np.isfinite(bounds).all() and bounds[0] <= bounds[1]+1e-6
                covered = valid and bounds[0] <= truth[0]+1e-6 and bounds[1] >= truth[1]-1e-6
                records.append(dict(case=name, method=method, cutoff=limits[method],
                                    ms=ms, returned=valid, covered=covered,
                                    width=bounds[1]-bounds[0] if valid else np.nan))
        print(name, limits, flush=True)
    out = pd.DataFrame(records).groupby(['case', 'method'], sort=False).agg(
        reps=('ms', 'size'), cutoff=('cutoff', 'first'), median_ms=('ms', 'median'),
        coverage=('covered', 'mean'), returned=('returned', 'mean'), width=('width', 'mean'))
    out.to_csv('reports/kl-calibration.csv')


def exact_boundary():
    """Enumerate treated counts when control risk is zero and treated risk .006."""
    n, p = 500, .006
    k = np.arange(n+1)
    # Under the true risk difference, candidate risks are (x-p, x).
    # The smaller stationary root maximizes the concave log likelihood,
    # after clipping to the admissible segment p <= x <= 1.
    h = n*(2+p)+k
    x = np.clip(2*k*(1+p)/(h+np.sqrt(h*h-8*n*k*(1+p))), p, 1.)
    score = kl_div(k, n*x)+kl_div(n-k, n*(1-x))-n*np.log(1+p-x)
    maps = [np.eye(2), np.eye(2)]
    limits = thresholds(maps, [n, n], certify_moments(n))
    mass = binom.pmf(k, n, p)
    lo, hi = clopper_pearson(k, n, 2)
    cp_hits = (lo-hi[0] <= p) & (hi-lo[0] >= p)
    rows = []
    for method, c in limits.items():
        hits = cp_hits if method == 'CP' else score <= c
        rows.append(dict(method=method, coverage=mass[hits].sum(),
                         min_hit=k[hits].min(), max_hit=k[hits].max()))
    return pd.DataFrame(rows)


def observable_coverage(reps=1000):
    """Evaluate whether the population tables themselves lie in each region."""
    moments = certify_moments()
    records = []
    for i, (name, maps, _, sizes, probabilities) in enumerate(designs()):
        rng = np.random.default_rng(240101+i)
        limits = thresholds(maps, sizes, moments)
        draws = [[rng.multinomial(n, p) for n, p in zip(sizes, probabilities)]
                 for _ in range(reps)]
        d = sum(len(p)-1 for p in probabilities)
        accepted = np.ones(reps, dtype=bool)
        score = np.zeros(reps)
        for n, p, sample in zip(sizes, probabilities, zip(*draws)):
            x = np.stack(sample)
            score += kl_div(x, n*p).sum(axis=1)
            g = 1
            while g < len(p):
                cells = x.reshape(reps, g, 2, -1).sum(axis=3)
                pop = p.reshape(g, 2, -1).sum(axis=2)
                mass = pop.sum(axis=1)
                lo, hi = clopper_pearson(cells[:, :, 1], cells.sum(axis=2), d)
                accepted &= ((lo*mass <= pop[:, 1]) & (hi*mass >= pop[:, 1])).all(axis=1)
                g *= 2
        for method, c in limits.items():
            success = accepted if method == 'CP' else score <= c
            records.append(dict(case=name, method=method, contained=success.mean()))
    return pd.DataFrame(records)


if __name__ == '__main__':
    compare()
    exact_boundary().to_csv('reports/kl-boundary.csv', index=False)
    observable_coverage().to_csv('reports/kl-observable.csv', index=False)

"""Exact and simulated coverage of the projected risk in a common-risk model."""
import numpy as np
import pandas as pd
from scipy.stats import binom, chi2
from scipy.special import kl_div

from autobounds.workflows.projection import clopper_pearson


def single(n, p):
    """Enumerate the whole binomial support. p is the risk under do(X=1)."""
    k = np.arange(n+1)
    mass = binom.pmf(k, n, p)
    lo, hi = clopper_pearson(k, n, 1)
    score = kl_div(k, n*p) + kl_div(n-k, n*(1-p))
    return mass[score <= chi2.isf(.05, 1)/2].sum(), mass[(lo <= p) & (hi >= p)].sum()


def repeated(m, n, p, reps=50000):
    """m independent experimental samples of size n for the same causal risk."""
    rng = np.random.default_rng(5812+m+n)
    k = np.arange(n+1)
    score = kl_div(k, n*p)+kl_div(n-k, n*(1-p))
    lo, hi = clopper_pearson(k, n, m)
    cutoff = chi2.isf(.05, m)/2
    pooled_cutoff = chi2.isf(.05, 1)/2
    total = n*m
    hits = np.zeros(5)
    for start in range(0, reps, 500):
        x = rng.binomial(n, p, (min(500, reps-start), m))
        y = x.sum(axis=1)
        full = score[x].sum(axis=1)
        pooled = kl_div(y, total*p)+kl_div(total-y, total*(1-p))
        # The minimum over a common parameter is at the pooled estimate.
        left = lo[x.max(axis=1)]
        right = hi[x.min(axis=1)]
        hits += np.array([(full <= cutoff).sum(), (full-pooled > cutoff).sum(),
                          (pooled <= pooled_cutoff).sum(),
                          ((left <= p) & (p <= right)).sum(), (left > right).sum()])
    exact = binom.cdf(int(cutoff/(2*np.log(2))), m, .5) if n == 2 and p == .5 else np.nan
    return dict(sources=m, size=n, risk=p, reps=reps, exact=exact,
                **dict(zip(['wilks', 'empty', 'pooled_wilks', 'cp', 'cp_empty'], hits/reps)))


def scan_arms():
    """A two-arm risk difference with control risk zero. Enumerate all treated counts."""
    rows = []
    for n in [10, 50, 500, 2000]:
        k = np.arange(n+1)
        lo, hi = clopper_pearson(k, n, 2)
        for p in np.unique(np.r_[np.geomspace(.000001, .5, 500),
                                 -np.expm1(-chi2.isf(.05, 2)/(2*n))+1e-10]):
            h = n*(2+p)+k
            x = np.clip(2*k*(1+p)/(h+np.sqrt(h*h-8*n*k*(1+p))), p, 1)
            score = kl_div(k, n*x)+kl_div(n-k, n*(1-x))-n*np.log(1+p-x)
            mass = binom.pmf(k, n, p)
            hit = (lo-hi[0] <= p) & (hi-lo[0] >= p)
            rows.append(dict(n=n, p=p, wilks=mass[score <= chi2.isf(.05, 2)/2].sum(),
                             cp=mass[hit].sum()))
    df = pd.DataFrame(rows)
    return df.loc[df.groupby('n').wilks.idxmin()]


if __name__ == '__main__':
    rows = []
    for n in (10, 50, 500, 2000):
        for p in (-np.expm1(-chi2.isf(.05, 1)/(2*n))+1e-10, 2/n, .1, .5):
            w, cp = single(n, p)
            rows.append(dict(n=n, p=p, wilks=w, cp=cp))
    pd.DataFrame(rows).to_csv('reports/kl-single.csv', index=False)
    scan_arms().to_csv('reports/kl-two-arm.csv', index=False)
    df = pd.DataFrame([repeated(m, n, p) for n, p in [(2, .5), (100, .013), (100, .5)]
                       for m in [4, 16, 64, 256, 1024]])
    df.to_csv('reports/kl-repeated.csv', index=False)

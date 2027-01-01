"""Enumerate two-stratum interval coverage without random simulation."""

from functools import lru_cache
from math import comb, sqrt
from scipy.stats import binom
from pathlib import Path

import numpy as np
import pandas as pd

from autobounds.workflows.inference import InferenceWorkflow


@lru_cache(None)
def binomial(n, p):
    return binom.pmf(np.arange(n+1), n, p)


@lru_cache(None)
def sample(n, k, b):
    x = np.arange(max(0, b-n+k), min(k, b)+1)
    probs = np.array([comb(k, j)*comb(n-k, b-j)/comb(n, b) for j in x])
    return x / max(b, 1), probs


def bounds(q, tied):
    # For two binary potential outcomes with identical marginal risks.
    return np.stack([np.maximum(0, 2*q-1) if tied else q, q], axis=-1)


def interval(point, errors, mass):
    assert np.isclose(mass.sum(), 1)
    result = []
    for side, sign in enumerate((1, -1)):
        z = errors[:, side] * sign
        order = z.argsort()
        j = np.searchsorted(mass[order].cumsum(), .975 - 1e-13)
        result.append(point[side] - sign*z[order[j]])
    return np.array(result)


def conditional(n, b, n1, k0, k1, tied):
    counts = np.array([n-n1, n1])
    shares = counts / n
    est = bounds(np.array([k0, k1]) / np.maximum(counts, 1), tied)
    point = shares @ est
    scale = sqrt(b/(n-b))

    def draws(b1):
        b0 = b - b1
        x, px = sample(n-n1, k0, b0)
        y, py = sample(n1, k1, b1)
        return bounds(x, tied)[:, None], bounds(y, tied)[None, :], np.outer(px, py).ravel()

    errors, mass = [], []
    for j in range(max(0, b-n+n1), min(b, n1)+1):
        x, y, p = draws(j)
        errors.append((scale*((1-j/b)*x + j/b*y - point)).reshape(-1, 2))
        mass.append(p * (comb(n1, j)*comb(n-n1, b-j)/comb(n, b)))
    whole = interval(point, np.vstack(errors), np.concatenate(mass))
    weight_error = (np.arange(n+1)/n - shares[1])[:, None]*(est[1]-est[0])
    weight_mass = binomial(n, shares[1])
    # Group order in the package follows first appearance in the sample.
    workflow = InferenceWorkflow(None)
    for first, probability in enumerate(shares):
        if not probability:
            continue
        order = [first, 1-first]
        allocation = workflow._allocate_strata_counts(counts[order], b)[order]
        x, y, p = draws(allocation[1])
        deviations = [x-est[0], y-est[1]]
        fixed = scale * (shares[0]*deviations[0] + shares[1]*deviations[1])
        local = np.zeros_like(fixed)
        for i, (m, size) in enumerate(zip(allocation, counts)):
            if 0 < m < size:
                local += shares[i] * sqrt(m/(size-m)) * deviations[i]
        yield "whole", probability, whole
        yield "fixed", probability, interval(point, fixed.reshape(-1, 2), p)
        for name, error in [("hybrid_global", fixed), ("hybrid_local", local)]:
            combined = error.reshape(-1, 1, 2) + weight_error[None, :, :]
            yield name, probability, interval(
                point, combined.reshape(-1, 2), np.outer(p, weight_mass).ravel())


def audit(n=24, b=9):
    scenarios = [
        ("composition_only", .25, 0., 1., False),
        ("balanced", .5, .2, .8, False),
        ("rare", .05, .2, .8, False),
        ("tie", .5, .5, .5, True),
        ("near_tie", .25, .45, .55, True),
    ]
    rows = []
    for tied in (False, True):
        cases = [s for s in scenarios if s[-1] == tied]
        totals = {}
        for n1 in range(n+1):
            for k0 in range(n-n1+1):
                for k1 in range(n1+1):
                    for method, order_prob, ci in conditional(n, b, n1, k0, k1, tied):
                        for name, p, q0, q1, _ in cases:
                            mass = (binomial(n, p)[n1] * binomial(n-n1, q0)[k0]
                                    * binomial(n1, q1)[k1] * order_prob)
                            target = np.array([1-p, p]) @ bounds(np.array([q0, q1]), tied)
                            covered = ci[0] <= target[0]+1e-12 and ci[1] >= target[1]-1e-12
                            totals.setdefault((name, method), np.zeros(3))[:] += mass*np.array(
                                [1., float(covered), max(0., ci[1]-ci[0])])
        for (name, method), (total, coverage, width) in totals.items():
            assert np.isclose(total, 1)
            rows.append(dict(n=n, b=b, case=name, method=method,
                             coverage=coverage, mean_width=width))
    return pd.DataFrame(rows)


def rare_group(n=1000, b=125, p=.01):
    """Exact enumeration up to a bounded binomial tail. Common group has zero risk."""
    cutoff = int(binom.isf(1e-13, n, p))
    assert binom.sf(cutoff, n, p) < 1e-12
    rows = []
    for risk in (1., .5):
        totals = {}
        for n1 in range(cutoff+1):
            for successes, prob in enumerate(binomial(n1, risk)):
                if not prob:
                    continue
                for method, order_prob, ci in conditional(n, b, n1, 0, successes, False):
                    covered = ci[0] <= p*risk+1e-12 and ci[1] >= p*risk-1e-12
                    mass = binomial(n, p)[n1] * prob * order_prob
                    totals.setdefault(method, np.zeros(3))[:] += mass*np.array(
                        [1., float(covered), max(0., ci[1]-ci[0])])
        for method, (total, coverage, width) in totals.items():
            assert abs(total - 1) < 1e-12
            rows.append(dict(n=n, b=b, case=f"rare_risk_{risk:g}", method=method,
                             coverage=coverage, mean_width=width))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    results = pd.concat([audit(), rare_group()], ignore_index=True)
    results.to_csv(Path("reports/strata-weight-audit.csv"), index=False)
    print(results.pivot(index="case", columns="method", values="coverage"))

"""Independent enumeration checks for the finite-sample KL experiment."""
from math import comb

import numpy as np
import pytest

pytest.importorskip("scipy")
pytest.importorskip("clarabel")
from scipy.special import kl_div
from scipy.stats import binom

from examples.kl_calibration import certify_moments, exact_boundary, thresholds


@pytest.fixture(scope='module')
def moments():
    return certify_moments()


def test_certificates_cover_enumerated_binomial_moments(moments):
    for n in [1, 2, 3, 4, 5, 7, 10, 20, 31]:
        k = np.arange(n+1)
        for p in [0, .001, .01, .1, .25, .5, .8, .99, 1]:
            mass = binom.pmf(k, n, p)
            use = mass > 0
            s = kl_div(k[use], n*p)+kl_div(n-k[use], n*(1-p))
            assert mass[use] @ np.exp(.5*s) <= moments[n]


def test_small_multinomial_exact_tail_enumeration(moments):
    n = 16
    limit = thresholds([np.eye(3)], [n], moments)['half-moment']
    counts = np.array([(i, j, n-i-j) for i in range(n+1) for j in range(n-i+1)])
    coef = np.array([comb(n, i)*comb(n-i, j) for i, j, _ in counts])
    for a in range(11):
        for b in range(11-a):
            p = np.array([a, b, 10-a-b])/10
            mass = coef*np.prod(p**counts, axis=1)
            assert mass.sum() == pytest.approx(1)
            score = kl_div(counts, n*p).sum(axis=1)
            assert mass[score > limit].sum() <= .05


def test_exact_boundary_coverage():
    d = exact_boundary().set_index('method')
    expected = binom.cdf(8, 500, .006)-binom.pmf(0, 500, .006)
    assert d.loc['Wilks', 'coverage'] == pytest.approx(expected)
    assert expected < .95
    assert (d.drop(index='Wilks').coverage >= .95).all()

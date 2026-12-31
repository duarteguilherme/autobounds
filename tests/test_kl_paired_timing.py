"""Check that timing both endpoints preserves the intended intervals."""
import pytest

pytest.importorskip('clarabel')
pytest.importorskip('scipy')

from scipy.stats import binom, chi2

from examples.kl_paired_timing import counts_for, measure, pooled_interval


@pytest.mark.parametrize('successes', [0, 2, 100])
def test_pooled_likelihood_endpoints(successes):
    cutoff = chi2.isf(.05, 1)/2
    lo, hi = pooled_interval(successes, 100, True, cutoff)
    peak = binom.logpmf(successes, 100, successes/100)
    for p in (lo, hi):
        if p in (0, 1):
            assert p == successes/100
        else:
            assert peak-binom.logpmf(successes, 100, p) == pytest.approx(cutoff)


@pytest.mark.parametrize('kl', [False, True])
def test_timed_rare_case_preserves_primal_dual_bounds(kl):
    obs, trials = counts_for(4, 'rare', 30340, 84)
    row = measure(4, obs, trials, kl)
    for side in ('lo', 'hi'):
        assert row[side+'_status'] in ('Solved', 'AlmostSolved')
        assert row[side] == pytest.approx(row[side+'_primal'], abs=1e-6)
    assert row['lo'] <= .008366666666666666 < .13386666666666666 <= row['hi']

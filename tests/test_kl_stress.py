"""Regression checks for the stress benchmarks."""
import numpy as np
import pytest

pytest.importorskip('scipy')

from examples.kl_coverage_stress import repeated, single
from examples.kl_stress import fixture, factors
from autobounds import Bounder


def test_sparse_exact_coverage():
    wilks, cp = single(500, .004)
    assert wilks == pytest.approx(.8488592481)
    assert cp == pytest.approx(.9836528293)


def test_repeated_studies_exact_and_simulated():
    row = repeated(64, 2, .5, reps=20000)
    assert row['exact'] == pytest.approx(.353990377)
    assert abs(row['wilks']-row['exact']) < .015
    assert row['cp'] == 1
    assert row['cp_empty'] == 0
    assert row['empty'] <= 1-row['wilks']


@pytest.mark.parametrize('name', ['frontdoor', 'napkin', 'triple', 'parallel', 'benefit', 'five'])
def test_log_factorization_matches_joint_cell_likelihood(name):
    graph, table, p, sizes = fixture(name)
    problem = Bounder(graph, sizes)
    rng = np.random.default_rng(214)
    counts = rng.multinomial(1000, p)
    weights = factors(problem, table, counts)
    # The polynomial identity must hold even before probability normalization.
    values = {n: rng.uniform(.01, .1) for n in sorted({n for group in weights for n in group})}
    direct = 0.
    for row, k in zip(table.values, counts):
        if k == 0:
            continue
        query = '&'.join(f'{key}={value}' for key, value in zip(table.columns, row))
        mass = sum(coef*np.prod([values[n] for n in term])
                   for coef, term in problem.p(query)._event)
        direct += k*np.log(mass)
    split = sum(w*np.log(sum(values[n] for n in group))
                for group, w in weights.items())
    assert split == pytest.approx(direct)


@pytest.mark.parametrize('use_kl', [True, False])
def test_factorial_marginal_reduction_matches_all_64_response_types(use_kl):
    pytest.importorskip('clarabel')
    from scipy.stats import chi2
    from examples.kl_factorial_scale import solve
    from examples.kl_projection_comparison import cp_direct, kl_direct, designs
    _, maps, c, n, p = list(designs())[-1]
    rng = np.random.default_rng(765)
    counts = [rng.multinomial(size, prob) for size, prob in zip(n, p)]
    expected = (kl_direct(maps, counts, c, chi2.isf(.05, 11)/2) if use_kl
                else cp_direct(maps, counts, c))
    for dense in [False, True]:
        r = solve(2, counts[0], np.stack(counts[1:]), use_kl, dense)
        for suffix in ['', '_primal']:
            np.testing.assert_allclose([r['lo'+suffix], r['hi'+suffix]], expected, atol=1e-6)

"""Check population targets and the nonlinear benchmark against SCIP."""
import numpy as np
import pytest

pytest.importorskip('scipy')

from examples.nonlinear_projection import design, parallel_truth, sharp, solve


@pytest.mark.parametrize('name, expected', [
    ('frontdoor', [.24, .24]), ('benefit', [.525, .725]),
    ('ties', [0, .5]), ('sparse', [.748, .849]), ('rare', [.002, .002]),
])
def test_population_bounds_are_invariant_to_count_scale(name, expected):
    p = design(name)[2]
    for multiplier in [1, 100000]:
        np.testing.assert_allclose(sharp(name, p[None]*multiplier)[0], expected)


def test_parallel_identified_interval():
    np.testing.assert_allclose(parallel_truth(), [.021, .294])


@pytest.mark.parametrize('projected', [True, False])
def test_bilinear_benefit_bounds_agree_with_scip(projected):
    graph, table, p, _ = design('benefit')
    counts = np.random.default_rng(7743).multinomial(1000, p)
    expected = sharp('benefit', counts[None], projected)[0]
    result = solve(graph, table, counts, 'benefit', projected, 10)
    assert result['degree'] == 2
    for suffix in ['', '_primal']:
        np.testing.assert_allclose([result['lo'+suffix], result['hi'+suffix]],
                                   expected, atol=1e-5)

"""Check population identification, calibration and a pooled baseline."""
import numpy as np
import pytest

pytest.importorskip('scipy')
pytest.importorskip('clarabel')

from examples.kl_coverage_stress import single
from examples.kl_distinct_arms import design, population, run
from examples.kl_projection_comparison import designs, population as full_lp


@pytest.mark.parametrize('kind', ['regular', 'rare', 'binding'])
def test_true_factorial_interval_matches_full_response_lp(kind):
    obs, risks = design(2, kind)
    assert len(set(risks)) == 4
    _, maps, target, _, _ = list(designs())[-1]
    probabilities = [obs]+[np.array([1-p, p]) for p in risks]
    np.testing.assert_allclose(population(obs, risks), full_lp(maps, probabilities, target))


@pytest.mark.parametrize('kl', [False, True])
def test_containment_implies_causal_coverage(kl):
    rows = run((2, 'rare', 100, 100, 30312, 10, kl))
    assert all(not row['unresolved'] for row in rows)
    assert any(row['joint'] for row in rows)
    assert all(not row['joint'] or row['covered'] for row in rows)


def test_common_risk_pooled_exact_probability():
    kl, cp = single(6400, .013)
    assert kl == pytest.approx(.9462409834)
    assert cp == pytest.approx(.9533376554)

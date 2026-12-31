"""Check the research benchmark against analytic and independent LP bounds."""
import numpy as np
import pytest

pytest.importorskip("scipy")
pytest.importorskip("clarabel")

from examples.kl_projection_comparison import (
    cutoff, cp_direct, cp_lp, designs, kl_cuts, kl_direct, population,
)


def test_all_zero_event_respects_probability_mass_of_unobserved_cells():
    n = 100
    maps, samples, target = [np.eye(2)], [np.array([n, 0])], np.array([0., 1.])
    c = cutoff(1)
    expected = [0, 1-np.exp(-c/n)]
    np.testing.assert_allclose(kl_direct(maps, samples, target, c), expected, atol=1e-6)
    np.testing.assert_allclose(kl_cuts(maps, samples, target, c)[0], expected, atol=2e-6)
    np.testing.assert_allclose(cp_direct(maps, samples, target), [0, 1-.025**(1/n)], atol=1e-6)


def test_fusion_cones_agree_with_lp_and_cutting_planes():
    _, maps, objective, n, probs = list(designs())[-1]
    np.testing.assert_allclose(population(maps, probs, objective), [.58225, .71725])
    rng = np.random.default_rng(42)
    counts = [rng.multinomial(size, p) for size, p in zip(n, probs)]
    np.testing.assert_allclose(cp_direct(maps, counts, objective),
                               cp_lp(maps, counts, objective), atol=1e-6)
    bounds, _, excess = kl_cuts(maps, counts, objective, cutoff(11))
    assert excess < 1e-4
    np.testing.assert_allclose(bounds, kl_direct(maps, counts, objective, cutoff(11)), atol=2e-6)

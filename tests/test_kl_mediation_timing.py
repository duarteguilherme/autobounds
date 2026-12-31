"""Check both conic endpoints against the converged SCIP seed 9000."""
import pytest

pytest.importorskip('clarabel')
pytest.importorskip('pyscipopt')

from examples.kl_mediation_timing import benchmark


@pytest.mark.parametrize('kl, lower, upper', [
    (False, -0.412458593, 0.858515342),
    (True, -0.373761796, 0.834581552),
])
def test_mediation_cones_match_scip(kl, lower, upper):
    row = benchmark(9000, kl)
    for suffix in ('', '_primal'):
        assert row['lo'+suffix] == pytest.approx(lower, abs=1e-6)
        assert row['hi'+suffix] == pytest.approx(upper, abs=1e-6)

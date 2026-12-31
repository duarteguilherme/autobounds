"""Regression checks for rectangular confidence regions."""
import numpy as np
import pandas as pd
import pytest

from autobounds import DAG, causalProblem
from autobounds.workflows.projection import clopper_pearson

pytest.importorskip("scipy")


def test_empty_prefix_and_zero_successes():
    lo, hi = clopper_pearson(np.array([0, 0, 10]), np.array([0, 10, 10]), 3)
    edge = (.05 / 6)**.1
    np.testing.assert_allclose(lo, [0, 0, edge])
    np.testing.assert_allclose(hi, [1, 1-edge, 1])


@pytest.mark.parametrize("loader", ["read_data", "load_data"])
def test_projection_retains_unobserved_arm_and_assumptions(loader):
    model = causalProblem(DAG("X -> Y"))
    raw = pd.DataFrame({"X": [0]*20, "Y": [0]*20})
    getattr(model, loader)(raw=raw)
    model.set_ate("X", "Y")
    model.add_constraint(model.p("Y(X=1)=1"), "<=", .8)
    size = len(model._operation_log)
    result = model.solve(ci=True, ci_method="projection", alpha=.1)
    assert result["status"] == "converged"
    assert result["splits"] == 3
    assert len(model._operation_log) == size
    for field in ("dual", "primal"):
        assert result["lower"][field] == pytest.approx((.1/6)**.05-1)
        assert result["upper"][field] == pytest.approx(.8)


def test_incompatible_observational_samples_report_infeasible():
    model = causalProblem(DAG("X -> Y"))
    for y in (0, 1):
        model.read_data(raw=pd.DataFrame({"X": [0]*100, "Y": [y]*100}))
    model.set_ate("X", "Y")
    result = model.solve(ci=True, ci_method="projection")
    assert result["status"] == "infeasible"
    assert result["outer"] is None
    assert result["splits"] == 6


def test_iv_simulation_envelopes_agree_with_response_lp():
    from examples.projection_comparison import A, iv_bounds, lp

    rng = np.random.default_rng(492)
    matrix = A.reshape(8, 16)
    samples = np.vstack([rng.dirichlet(np.ones(16), 20) @ matrix.T,
                         rng.dirichlet(np.ones(4), (20, 2)).reshape(20, 8),
                         matrix.T])
    expected = [lp(matrix, p) for p in samples]
    np.testing.assert_allclose(iv_bounds(samples), expected, atol=1e-9)


def test_iv_projection_agrees_with_independent_linear_program():
    from examples.projection_comparison import projection
    from examples.projection_timing import problem_for

    counts = np.array([120, 20, 11, 19, 10, 7, 44, 95])
    problem = problem_for("iv", counts)
    result = problem.solve(ci=True, ci_method="projection")
    assert result["status"] == "converged"
    np.testing.assert_allclose(result["outer"], projection("iv", counts), atol=1e-6)


@pytest.mark.parametrize("index", [-1, -2])
def test_multilevel_projection_matches_mediation_lp(index):
    from examples.projection_comparison import designs, projection, plugin
    from examples.projection_timing import problem_for

    _, kind, p, _ = list(designs(1000))[index]
    counts = np.random.default_rng(54).multinomial(1000, p)
    problem = problem_for(kind, counts)
    result = problem.solve(ci=True, ci_method="projection")
    assert result["status"] == "converged"
    np.testing.assert_allclose(result["outer"], projection(kind, counts), atol=1e-6)
    point = problem.solve(verbose_result=False, theta=-1)
    np.testing.assert_allclose([point["point lb dual"], point["point ub dual"]],
                               plugin(kind, counts)[0], atol=1e-6)


def test_mediation_population_targets():
    from examples.projection_comparison import designs

    cases = list(designs(1000))
    np.testing.assert_allclose(cases[-2][-1], [-.25, .75])
    np.testing.assert_allclose(cases[-1][-1], [.43, .55])

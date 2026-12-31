"""Solver selection must preserve likelihoods, assumptions and infeasibility."""
import numpy as np
import pandas as pd
import pytest

from autobounds import DAG, causalProblem
from autobounds.Q import Query
from autobounds.workflows.likelihood import cell_factors

pytest.importorskip("scipy")


def test_rectangular_support_requires_every_combination():
    terms = [(1, [a, b]) for a in ("a", "b") for b in ("c", "d")]
    assert len(cell_factors(Query(terms))) == 2
    partial = Query(terms[:-1])
    assert cell_factors(partial) == [partial]


def project(problem, **kwargs):
    return problem.solve(ci=True, ci_method="projection", verbose_result=False,
                         maxtime=10, **kwargs)


@pytest.mark.parametrize("method,expected", [
    ("cp", [-.412458593, .858515342]), ("kl", [-.373761796, .834581552]),
])
def test_automatic_conic_mediation_matches_scip(method, expected):
    pytest.importorskip("clarabel")
    from examples.projection_timing import problem_for
    from examples.five_level_mediation import mediation_data

    p = mediation_data()[1].prob.to_numpy(float)
    model = problem_for("mediation", np.random.default_rng(9000).multinomial(1000, p))
    result = project(model, projection_method=method)
    assert result["solver"] == "clarabel"
    assert result["status"] == "converged"
    for field in ("primal", "dual"):
        np.testing.assert_allclose([result[s][field] for s in ("lower", "upper")],
                                   expected, atol=1e-6)


def trial():
    model = causalProblem(DAG("X -> Y"))
    model.read_data(raw=pd.DataFrame({"Y": [1]*35+[0]*65}), do="X=1")
    model.set_estimand(model.p("Y(X=1)=1"))
    return model


@pytest.mark.parametrize("solver", ["scip", "auto"])
def test_single_arm_likelihood_matches_binomial(solver):
    from scipy.stats import chi2
    from scipy.special import rel_entr

    result = project(trial(), projection_method="kl", solver=solver)
    assert result["status"] == "converged"
    if solver == "scip":
        assert result["solver"] == solver
    for p in result["outer"]:
        lr = 200*(rel_entr(.35, p)+rel_entr(.65, 1-p))
        assert lr == pytest.approx(chi2.isf(.05, 1), abs=.0003)


def test_nonlinear_assumption_dispatches_to_scip():
    model = trial()
    p = model.p("Y(X=1)=1")
    model.add_constraint(p*p, "<=", .16)
    result = project(model, projection_method="kl")
    assert result["solver"] == "scip"
    assert result["upper"]["dual"] == pytest.approx(.4, abs=1e-5)


def test_positive_count_at_impossible_cell_is_infeasible():
    model = trial()
    model.add_constraint(model.p("Y(X=1)=1"), "==", 0)
    result = project(model, projection_method="kl")
    assert result["status"] == "infeasible"
    assert result["outer"] is None


def test_unavailable_clarabel_falls_back(monkeypatch):
    import sys
    monkeypatch.setitem(sys.modules, "clarabel", None)
    result = project(trial())
    assert result["solver"] == "scip"
    assert result["status"] == "converged"

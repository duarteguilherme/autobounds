"""Minimum-KL subsampling and the monotonicity reversal in Hasse Appendix A."""
from itertools import product
import json
from math import inf, log, sqrt

import numpy as np
import pandas as pd
import pytest

from autobounds import DAG, causalProblem
from autobounds.workflows import kl_subsampling as kl

pytest.importorskip("scipy")


def iv(counts=(50, 25, 20, 5, 45, 20, 31, 4)):
    graph = DAG("Z -> D, D -> Y, U -> D, U -> Y", unob="U")
    graph.order = list("ZDY")
    model = causalProblem(graph)
    rows = np.repeat(list(product(range(2), repeat=3)), counts, axis=0)
    model.read_data(raw=pd.DataFrame(rows, columns=list("ZDY")))
    model.add_assumption(model.p("D(Z=0)=1&D(Z=1)=0"))
    model.set_ate("D", "Y")
    return model


def run(model, **options):
    kwargs = dict(nsamples=5, seed=41, maxtime=5, verbose_result=False)
    return model.solve(ci=True, ci_method="kl_subsampling", **{**kwargs, **options})


@pytest.mark.parametrize("solver", ["auto", "scip"])
def test_guide_minimum_kl_projection_and_sharp_endpoints(solver):
    result = run(iv(), solver=solver, nsamples=2)
    full = result["full_sample"]
    assert full["status"] == "repaired"
    law = np.array(full["law"]).reshape(2, 4)
    q = law/law.sum(axis=1, keepdims=True)
    np.testing.assert_allclose(q[:, 3], .045, atol=1e-5)
    q0 = np.array([.50, .25, .20])*.955/.95
    q1 = np.array([.45, .20, .31])*.955/.96
    d = .045 - q0[1]
    np.testing.assert_allclose(full["bounds"], [d-q0[2]-.045, d+q1[:2].sum()], atol=1e-5)
    assert full["gap"] < 1e-5
    assert full["loss"] == pytest.approx(.05828825, abs=1e-5)
    json.dumps(result, allow_nan=False)


def test_compatible_anchor_uses_both_endpoint_errors(monkeypatch):
    estimates = iter([[.1, .5], [.2, .7], [.05, .2], [.55, .8], [.05, .6]])
    monkeypatch.setattr(kl, "_estimate", lambda *args: dict(
        status="compatible", bounds=next(estimates)))
    result = run(iv(), alpha=.25, nsamples=4, subsample_size=40)
    assert result["joint_cutoff"] == pytest.approx(.3)
    np.testing.assert_allclose(result["outer"], [-.05, .65])


def test_unresolved_draws_keep_their_place_in_order_statistic():
    errors = list(range(950)) + [inf]*50
    assert kl._interval([0, 0], errors, .05, .001, (-1, 1))[0] == 949
    errors[0] = inf
    assert kl._interval([0, 0], errors, .05, .001, (-1, 1)) == (None, [-1, 1])
    assert kl._interval([0, 0], errors, .05, .001, (None, None)) == (None, None)


def test_failed_screen_skips_draws():
    result = run(iv((0, 0, 0, 100, 100, 0, 0, 0)))
    assert result["status"] == "rejected"
    assert result["full_sample"]["loss"] > result["screen_cutoff"]
    assert result["draws"] == 0 and result["outer"] is None


def test_inaccurate_repair_does_not_reject_model(monkeypatch):
    monkeypatch.setattr(kl, "fit_conic", lambda *args: None)
    monkeypatch.setattr(kl, "_scip", lambda *args: None)
    result = run(iv())
    assert result["status"] == "unresolved"
    assert result["outer"] is None


def test_no_treatment_does_not_pin_unreported_outcomes():
    result = run(iv((1000, 0, 0, 0, 0, 0, 0, 0)))
    assert result["subsample size b"] == 100
    assert result["subsampling multiplier"] == pytest.approx(sqrt(100/900))
    assert result["full_sample"]["status"] == "compatible"
    np.testing.assert_allclose(result["outer"], [0., 1.], atol=1e-6)


def test_screen_exact_small_polynomial():
    # For n=k=2, G(t)=1+t+t^2/2. The minimizing t is 1 at alpha=.05.
    assert kl.guo_richardson_cutoff(2, 2, .05) == pytest.approx(log(50))


def test_reproducible_boundary_repairs():
    problem = iv((50, 25, 20, 5, 45, 20, 25, 10))
    first = run(problem, nsamples=15)
    second = run(problem, nsamples=15)
    assert first["full_sample"]["status"] == "compatible"
    assert first["repaired_draws"] > 0
    assert first["unresolved_draws"] == 0
    np.testing.assert_allclose(first["outer"], second["outer"], atol=1e-6)


def test_reject_multiple_samples():
    model = iv()
    model.read_data(raw=pd.DataFrame({"Y": [1, 0]}), do="D=1")
    with pytest.raises(ValueError, match="one raw sample"):
        run(model)


def test_impossible_observed_cell_rejects_before_drawing():
    model = iv()
    model.add_constraint(model.p("Z=1"), "==", 0)
    result = run(model)
    assert result["status"] == "rejected"
    assert result["draws"] == 0


def test_nonlinear_assumption_retained_on_fixed_arm():
    model = causalProblem(DAG("X -> Y"))
    model.read_data(raw=pd.DataFrame({"Y": [0]*60+[1]*40}), do="X=1")
    risk = model.p("Y(X=1)=1")
    model.add_constraint(risk*risk, "<=", .25)
    model.set_estimand(risk)
    result = run(model, nsamples=2, subsample_size=99)
    assert result["full_sample"]["status"] == "compatible"
    np.testing.assert_allclose(result["full_sample"]["bounds"], [.4, .4], atol=1e-6)

"""Deterministic checks for discrete covariate estimands and uncertainty."""

import numpy as np
import pandas as pd
import pytest

from autobounds import DAG, UnsupportedModelError, causalProblem
from autobounds.workflows.stratum_projection import _extreme


def grouped():
    problem = causalProblem(DAG("D -> Y"))
    raw = pd.DataFrame({"X": [0] * 9 + [1], "D": [0] * 9 + [1], "Y": [0] * 10})
    problem.read_data(raw, covariates=["X"])
    problem.set_estimand(problem.p("D=1"))
    return problem


def test_population_draws_reweight_and_allow_absent_strata():
    problem = grouped()
    with pytest.warns(UserWarning, match="Sparse"):
        result = problem.solve(ci=True, nsamples=8, subsample_size=3, seed=42,
                               return_subsample_dfs=True, verbose_result=False,
                               covariate_target="population", theta=-1)
    shares = [draw.D.mean() for draw in result["subsample raw dfs"]]
    assert set(shares) == {0., 1 / 3}
    assert result["inference"]["covariate_weights"] == "resampled_rows"
    assert result["inference"]["support"]["singletons"] == 1
    for q, key in [(0.975, "2.5% lb bounds"), (0.025, "97.5% ub bounds")]:
        expected = .1 - np.sqrt(3/7) * (np.quantile(shares, q) - .1)
        assert result[key] == pytest.approx(expected, abs=1e-6)


def test_population_weight_extrema_obey_sum_constraint():
    lo, hi = np.array([.1, .2, .2]), np.array([.3, .6, .8])
    values = np.array([-1., .5, 1.])
    assert _extreme(values, lo, hi, False) == pytest.approx(-.3 + .5*.5 + .2)
    assert _extreme(values, lo, hi, True) == pytest.approx(-.1 + .2*.5 + .7)


def test_population_projection_includes_unseen_groups_and_budgets():
    pytest.importorskip("scipy")
    model = grouped()
    options = dict(ci=True, ci_method="projection", verbose_result=False)
    fixed = model.solve(**options)
    population = model.solve(**options, covariate_target="population",
                             covariate_support=pd.DataFrame({"X": [0, 1, 2]}))
    assert population["status"] == "converged"
    unseen = population["sources"][-1]
    assert unseen["n"] == 0 and unseen["weight_limits"][1] > 0
    assert unseen["outer"] == pytest.approx([0, 1], abs=1e-6)
    for result in (fixed, population):
        spent = sum(row["alpha"] for row in result["sources"]) + result["weight_alpha"]
        assert spent == pytest.approx(.05)
    assert population["outer"][0] < fixed["outer"][0]
    assert population["outer"][1] > fixed["outer"][1]
    expected = np.array([row["outer"] for row in fixed["sources"]])
    assert fixed["outer"] == pytest.approx(np.array([.9, .1]) @ expected)


@pytest.mark.parametrize("support", [None, pd.DataFrame({"X": [0]}),
                                     pd.DataFrame({"X": [0, 1, 1]})])
def test_population_projection_requires_exhaustive_support(support):
    with pytest.raises(ValueError, match="covariate_support"):
        grouped().solve(ci=True, ci_method="projection", covariate_target="population",
                        covariate_support=support)


def test_projection_remains_available_when_each_group_is_a_singleton():
    pytest.importorskip("scipy")
    model = causalProblem(DAG("D -> Y"))
    model.read_data(pd.DataFrame({"X": [0, 1], "D": [0, 1], "Y": [0, 1]}),
                    covariates=["X"])
    model.set_ate("D", "Y")
    with pytest.raises(ValueError, match="no subsampling variation"):
        model.solve(ci=True, nsamples=2, finite_population_correction=False)
    result = model.solve(ci=True, ci_method="projection", verbose_result=False)
    assert result["outer"][0] < 0 < result["outer"][1]


def test_projection_preserves_constraints_after_incompatible_point_solution():
    pytest.importorskip("scipy")
    model = grouped()
    model.add_assumption(model.p("D=1"), "==", .1)
    with pytest.raises(RuntimeError, match="Failed strata"):
        model.solve(ci=True, nsamples=2, verbose_result=False)
    result = model.solve(ci=True, ci_method="projection", verbose_result=False)
    assert result["outer"] == pytest.approx([.1, .1], abs=1e-6)
    assert len(result["sources"]) == 2


def test_product_guard_does_not_confuse_joint_events_and_marginal_products():
    def setup():
        model = causalProblem(DAG("D -> Y"))
        model.read_data(pd.DataFrame({"X": [0, 1], "D": [0, 1], "Y": [0, 1]}),
                        covariates=["X"])
        return model

    model = setup()
    d, y = model.p("D=1"), model.p("Y=1")
    model.set_estimand(d - 2 * (d * y) + y)
    for options in ({}, dict(ci=True, ci_method="projection")):
        with pytest.raises(UnsupportedModelError, match="product"):
            model.solve(**options)
    joint = setup()
    joint.set_estimand(2 * joint.p("D=1&Y=1") - joint.p("D=1"))
    result = joint.solve(verbose_result=False)
    assert result["point lb dual"] == pytest.approx(.5, abs=1e-6)


def test_crossfit_selects_opposite_fold_at_an_exact_tie():
    from autobounds.workflows.stratified import StratumFormula, crossfit_endpoints

    # L=max(p,1-p), U=1. Each training half selects its own observed cell,
    # which is absent in the independent half. Reusing that half gives 1.
    formula = StratumFormula(("D",), (2,), False, [([0], dict(
        lower=2, upper=1, scale=1, matrix=[[0, 1, 0], [0, 0, 1], [1, 0, 0]]))])
    raw = pd.DataFrame({"X": [0, 0], "D": [0, 1]})
    result = crossfit_endpoints(formula, raw, ["X"], 0)
    assert (result["lower"], result["upper"]) == (0., 1.)


def test_crossfit_missing_arm_uses_worst_case_and_keeps_original_bounds():
    pytest.importorskip("cdd.gmp")
    model = causalProblem(DAG("D -> Y"))
    model.read_data(pd.DataFrame({"X": [0]*6, "D": [1]*6, "Y": [1]*6}),
                    covariates=["X"])
    model.set_ate("D", "Y")
    result = model.solve(crossfit=True, seed=7, verbose_result=False, symbolic_timeout=10)
    assert result["point lb dual"] == pytest.approx(0.)
    assert result["point ub dual"] == pytest.approx(1.)
    assert result["crossfit"]["empty_validation_arms"] == 2
    assert result["crossfit"]["lower"] <= 0.
    assert result["crossfit"]["upper"] >= 1.
    with pytest.raises(ValueError, match="separate"):
        model.solve(ci=True, crossfit=True)


def test_exact_enumeration_at_tie_removes_inward_selection_bias():
    from itertools import product
    from autobounds.workflows.stratified import StratumFormula, crossfit_endpoints

    # For p=1/2 all 16 ordered samples are equally probable. The endpoints
    # max(p,1-p) and min(1+p,2-p) are both at a kink.
    formula = StratumFormula(("D",), (2,), False, [([0], dict(
        lower=2, upper=2, scale=1,
        matrix=[[0, 1, 0], [0, 0, 1], [1, 1, 0], [1, 0, 1]]))])
    plug_in, held_out = [], []
    for rows in product((0, 1), repeat=4):
        p = sum(rows) / 4
        plug_in.append((max(p, 1-p), min(1+p, 2-p)))
        raw = pd.DataFrame({"X": [0]*4, "D": rows})
        result = crossfit_endpoints(formula, raw, ["X"], 0)
        held_out.append((result["lower"], result["upper"]))
    assert np.mean(plug_in, axis=0) == pytest.approx([.6875, 1.3125])
    assert np.mean(held_out, axis=0) == pytest.approx([.5, 1.5])


def test_crossed_stratum_cannot_be_hidden_by_another_wide_interval(monkeypatch):
    from autobounds.Bounder import Bounder

    bounds = iter([(0., 1.), (.6, .5)])

    def solve(*args, **kwargs):
        lower, upper = next(bounds)
        return {f"point {side} {kind}": endpoint
                for side, endpoint in (("lb", lower), ("ub", upper))
                for kind in ("primal", "dual")}

    monkeypatch.setattr(Bounder, "solve", solve)
    result = grouped().solve(strata_solver="numeric", verbose_result=False)
    assert result["failed_strata"] == [{"X": 1}]
    assert np.isnan(result["point lb dual"])

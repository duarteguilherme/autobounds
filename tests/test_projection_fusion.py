"""Validate data fusion against a direct LP over all 64 factorial types."""
from itertools import product
import warnings

import numpy as np
import pandas as pd
import pytest

from autobounds import DAG, causalProblem

pytest.importorskip("scipy")
from scipy.optimize import linprog, OptimizeWarning
from scipy.stats import beta


def factorial():
    return causalProblem(DAG("A -> Y, B -> Y, U -> A, U -> B, U -> Y", unob="U"))


def samples():
    obs = pd.DataFrame(product(range(2), repeat=3), columns=list("ABY"))
    obs = obs.loc[obs.index.repeat([350, 100, 25, 25, 90, 360, 20, 30])]
    trials = {(0, 0): (300, 100), (0, 1): (150, 150),
              (1, 0): (100, 400), (1, 1): (100, 150)}
    arms = {key: pd.DataFrame({"Y": [0]*n0 + [1]*n1})
            for key, (n0, n1) in trials.items()}
    return obs.reset_index(drop=True), arms


def reference(obs, arms, order):
    types = np.array(list(product(range(2), repeat=6)))
    a, b = types[:, :2].T
    natural = dict(A=a, B=b, Y=types[np.arange(64), 2+2*a+b])
    rows = []

    def constrain(parent, child, n, k):
        tail = .05 / 22
        lower = beta.ppf(tail, k, n-k+1)
        upper = beta.ppf(1-tail, k+1, n-k)
        rows.extend([lower*parent-child, child-upper*parent])

    for depth, node in enumerate(order):
        for prefix in product(range(2), repeat=depth):
            selected = np.ones(len(obs), dtype=bool)
            parent = np.ones(64)
            for v, bit in zip(order, prefix):
                selected &= obs[v].to_numpy() == bit
                parent *= natural[v] == bit
            constrain(parent, parent*natural[node], selected.sum(), obs.loc[selected, node].sum())
    for (x, z), frame in arms.items():
        constrain(np.ones(64), types[:, 2+2*x+z], len(frame), frame.Y.sum())
    target = types[np.arange(64), 4+b]
    bounds = []
    for sign in (1, -1):
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=OptimizeWarning, message="Unrecognized options.*")
            res = linprog(sign*target, A_ub=rows, b_ub=np.zeros(len(rows)),
                          A_eq=np.ones((1, 64)), b_eq=[1], options={"threads": 1})
        assert res.success
        bounds.append(sign*res.fun)
    return bounds


@pytest.mark.parametrize("loader", ["read_data", "load_data"])
@pytest.mark.parametrize("pooled", [False, True])
def test_fuse_factorial_and_observational_samples(loader, pooled):
    obs, arms = samples()
    model = factorial()
    expected = reference(obs, arms, model._default_bounder.dag.order)
    model.read_data(raw=obs)
    model.set_estimand(model.p("Y(A=1)=1"))
    load = getattr(model, loader)
    if pooled:
        frame = pd.concat([arm.assign(A=a, B=b) for (a, b), arm in arms.items()])
        load(raw=frame, do=["A", "B"])
    else:
        for (a, b), arm in arms.items():
            load(raw=arm, do=f"A={a},B={b}")
            assert list(arm.columns) == ["Y"]
    result = model.solve(ci=True, ci_method="projection", verbose_result=False)
    assert result["status"] == "converged"
    assert result["splits"] == 11
    assert result["sample size n"] == 2450
    assert [s["n"] for s in result["sources"]] == [1000, 400, 300, 500, 250]
    assert sum(s["alpha"] for s in result["sources"]) == pytest.approx(.05)
    for field in ("primal", "dual"):
        np.testing.assert_allclose([result["lower"][field], result["upper"][field]],
                                   expected, atol=1e-6)


def test_randomized_assignment_is_not_a_natural_treatment_observation():
    model = causalProblem(DAG("X -> Y, U -> X, U -> Y", unob="U"))
    model.read_data(raw=pd.DataFrame({"X": [0]*100, "Y": [0]*100}))
    model.read_data(raw=pd.DataFrame({"Y": [1]*80}), do="X=1")
    model.set_ate("X", "Y")
    result = model.solve(ci=True, ci_method="projection")
    assert result["status"] == "converged"
    assert result["outer"][0] > .75
    assert result["outer"][1] == pytest.approx(1)


def test_conflicting_arms_are_infeasible_even_outside_target():
    model = factorial()
    model.set_estimand(model.p("Y(A=1)=1"))
    for y in (0, 1):
        model.read_data(raw=pd.DataFrame({"Y": [y]*100}), do="A=0,B=0")
    assert model.solve(ci=True, ci_method="projection")["status"] == "infeasible"


def test_pooled_arms_use_separate_denominators_in_point_replay():
    model = causalProblem(DAG("X -> Y, U -> X, U -> Y", unob="U"))
    model.read_data(raw=pd.DataFrame({"X": [0]*4+[1]*8, "Y": [0]*3+[1]+[0]*2+[1]*6}),
                    do=["X"])
    model.set_ate("X", "Y")
    result = model.solve(verbose_result=False)
    assert result["point lb dual"] == pytest.approx(.5)
    assert result["point ub dual"] == pytest.approx(.5)


@pytest.mark.parametrize("do", ["X=2", "X=0,X=1", "D=1", "X=1", ["Z"]])
def test_invalid_do_does_not_pollute_replay(do):
    model = causalProblem(DAG("X -> Y"))
    with pytest.raises(ValueError):
        model.read_data(raw=pd.DataFrame({"X": [0], "Y": [1]}), do=do)
    assert not model._operation_log


def test_interventional_margin_with_omitted_mediator():
    from autobounds import Bounder
    from autobounds.workflows.projection import add_projection_constraints

    # Compare the full nonlinear row independently of SCIP's convergence gap.
    model = Bounder(DAG("Z -> X, X -> M, M -> Y"))
    splits = add_projection_constraints(model, pd.DataFrame({"Y": [1]*40}), fixed={"X": 1})
    assert splits == 1
    row = model.constraints[-1]
    assert row[:-2] == model.p("Y(X=1)=0")._event
    assert row[-2][0] == pytest.approx(.025**(1/40)-1)
    assert row[-1] == (1, ["<="])


def test_projection_rejects_fixed_probability_summary_before_solve():
    model = causalProblem(DAG("X -> Y"))
    model.read_data(raw=pd.DataFrame({"X": [0, 1], "Y": [0, 1]}))
    model.load_data(summary=pd.DataFrame({"X": [1, 1], "Y": [0, 1], "prob": [.5, .5]}),
                    do=["X"])
    model.set_ate("X", "Y")
    with pytest.raises(ValueError, match="raw discrete"):
        model.solve(ci=True, ci_method="projection")


def test_joint_kl_matches_full_factorial_response_program():
    pytest.importorskip("clarabel")
    from scipy.stats import chi2
    from examples.kl_projection_comparison import designs, kl_direct

    obs, arms = samples()
    model = factorial()
    model.read_data(raw=obs)
    frame = pd.concat([arm.assign(A=a, B=b) for (a, b), arm in arms.items()])
    model.read_data(raw=frame, do=["A", "B"])
    model.set_estimand(model.p("Y(A=1)=1"))
    result = model.solve(ci=True, ci_method="projection", projection_method="kl",
                         verbose_result=False)
    assert result["solver"] == "clarabel"
    assert result["splits"] == 11
    _, maps, target, _, _ = list(designs())[-1]
    counts = [obs.value_counts().sort_index().to_numpy()]
    counts.extend(np.bincount(arm.Y) for arm in arms.values())
    expected = kl_direct(maps, counts, target, chi2.isf(.05, 11)/2)
    for field in ("dual", "primal"):
        np.testing.assert_allclose([result[s][field] for s in ("lower", "upper")],
                                   expected, atol=1e-6)

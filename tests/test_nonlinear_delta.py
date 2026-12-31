"""Nonlinear symbolic inference, regularity screens and endpoint orientation."""
from itertools import product
from math import sqrt
from statistics import NormalDist

import numpy as np
import pandas as pd
import pytest

from autobounds import DAG, UnsupportedModelError, causalProblem
from autobounds.workflows.directional import _intervals
from tests.test_multilinear import chain


def make_chain(risks):
    model = causalProblem(DAG("X -> M, M -> Y"))
    for i, (parent, child) in enumerate([("X", "M"), ("M", "Y")]):
        for level in range(2):
            k = round(1000*risks[2*i+level])
            model.read_data(raw=pd.DataFrame({child: [1]*k + [0]*(1000-k)}),
                            do=f"{parent}={level}")
    a = model.p("M(X=0)=0&M(X=1)=1")
    b = model.p("Y(M=0)=0&Y(M=1)=1")
    return model, a, b


def risk_ratio(counts):
    model = causalProblem(DAG("D -> Y, U -> D, U -> Y", unob="U"))
    rows = np.repeat(list(product((0, 1), repeat=2)), counts, axis=0)
    model.read_data(raw=pd.DataFrame(rows, columns=["D", "Y"]))
    model.set_estimand(model.p("D=1&Y=1"), div=model.p("D=1"))
    return model


def test_fractional_matches_conditional_risk_with_shared_counts():
    pytest.importorskip("cdd.gmp")
    model = risk_ratio([300, 200, 250, 250])
    result = model.solve(ci=True, seed=52, nsamples=50000, verbose_result=False)
    assert result["inference"]["envelope"] == "fractional"
    se = sqrt(.25/500)
    assert result["2.5% lb bounds"] == pytest.approx(.5-1.96*se, abs=.001)
    assert result["97.5% ub bounds"] == pytest.approx(.5+1.96*se, abs=.001)
    reference = model.solve(verbose_result=False)
    for kind in ("dual", "primal"):
        for side in ("lb", "ub"):
            key = f"point {side} {kind}"
            assert result[key] == pytest.approx(reference[key], abs=1e-6)


def test_weak_denominator_rejected_even_with_nonempty_cells():
    pytest.importorskip("cdd.gmp")
    model = risk_ratio([499, 499, 1, 1])
    with pytest.raises(UnsupportedModelError, match="denominator"):
        model.solve(ci=True, ci_method="directional_delta", verbose_result=False)


def test_product_gradient_matches_independent_calculation_and_symbolic_api():
    risks = [.2, .7, .3, .9]
    model, a, b = make_chain(risks)
    model.set_estimand(a*b)
    result = model.solve(ci=True, ci_method="vertex_delta", verbose_result=False)
    assert result["inference"]["envelope"] == "multilinear"
    assert result["point lb dual"] == pytest.approx(.30)
    assert result["point ub dual"] == pytest.approx(.49)
    se = sqrt((.6**2*(.16+.21) + .5**2*(.21+.09))/1000)
    assert result["2.5% lb bounds"] == pytest.approx(.30-NormalDist().inv_cdf(.975)*se)
    symbolic = chain()[0].solve()
    tables = [{label: k, None: 1000-k}
              for label, k in zip(["M0", "M1", "Y0", "Y1"], [200, 700, 300, 900])]
    direct = symbolic.directional_ci(tables)
    assert direct["ci method"] == result["ci method"] == "vertex_delta"
    assert direct["2.5% lb bounds"] == pytest.approx(result["2.5% lb bounds"])
    with pytest.raises(ValueError, match="exactly once"):
        symbolic.directional_ci(tables[:-1])


def test_tied_nonfactorable_target_matches_numerical_witnesses():
    model, a, b = make_chain([.2, .6, .2, .6])
    model.set_estimand(a + b - 2*a*b)
    result = model.solve(ci=True, ci_method="vertex_delta", verbose_result=False)
    info = result["inference"]
    assert info["selected_lower"] == info["selected_upper"] == 2
    assert info["calibration"] == "largest_marginal"
    reference = model.solve(verbose_result=False)
    for kind in ("primal", "dual"):
        for side in ("lb", "ub"):
            key = f"point {side} {kind}"
            assert result[key] == pytest.approx(reference[key], abs=1e-6)


def test_guard_switch_falls_back_instead_of_freezing_vertex():
    model, a, b = make_chain([.2, .8, .3, .9])
    model.set_estimand(a*b)
    with pytest.raises(UnsupportedModelError, match="feasibility condition"):
        model.solve(ci=True, ci_method="vertex_delta", verbose_result=False)


def test_stable_product_uses_subsampling_by_default(capsys):
    model, a, b = make_chain([.2, .7, .3, .9])
    model.set_estimand(a*b)
    with pytest.raises(UnsupportedModelError, match="linear-fractional"):
        model.solve(ci=True, ci_method="directional_delta", verbose_result=False)
    result = model.solve(ci=True, nsamples=3, seed=15)
    assert result["ci method"] == "recentered_subsampling"
    assert "linear-fractional" in result["inference"]["symbolic_fallback"]
    assert "Running Fang" not in capsys.readouterr().out


def test_direct_parametric_api_rejects_quadratic_candidates():
    import sympy as sp
    from autobounds.parametric import ParametricBounds
    p, target = sp.symbols("p target")
    bounds = ParametricBounds((p,), target, (target - p**2,), (), (), {})
    with pytest.raises(UnsupportedModelError, match="linear-fractional"):
        bounds.directional_ci([{"p": 60, None: 40}])


def test_near_tie_uses_largest_marginal_scale():
    rows = [[0, 1, 0], [-.49, 0, 2]]
    env = dict(lower=rows, upper=rows, counts=[[50, 50]], vertices=True,
               family="multilinear")
    result = _intervals(env, 10000, 42, 2.)
    assert result["inference"]["draws"] == 0
    assert result["2.5% lb bounds"] == pytest.approx(.50-.1*NormalDist().inv_cdf(.975))
    assert result["97.5% ub bounds"] == pytest.approx(.51+.1*NormalDist().inv_cdf(.975))


def test_parametric_wald_formula_uses_both_arm_covariances():
    pytest.importorskip("cdd.gmp")
    from tests.test_parametric import declaration, cells
    bounds = declaration(exclusion=True).solve()
    probabilities = cells(dict(a=.25, n=.25, w=.25, g0=.1875, g1=.0625, b0=.1875, b1=.5625))
    tables = [{k: int(v*1600) for k, v in probabilities.items() if tag in k}
              for tag in ["|Z=0", "|Z=1", "P(Z="]]
    result = bounds.directional_ci(tables, nsamples=50000, seed=42)
    assert result["point lb dual"] == pytest.approx(.5)
    # Influence function within each arm is (Y - .5 D) / .5 up to centering.
    variance = 0
    for table in tables[:2]:
        p = np.array(list(table.values()))/1600
        score = np.array([0, 2, -1, 1])
        variance += (p @ (score**2) - (p @ score)**2)/1600
    assert result["2.5% lb bounds"] == pytest.approx(.5-1.96*sqrt(variance), abs=.002)


def test_complier_effect_auto_matches_wald_and_scip():
    pytest.importorskip("cdd.gmp")
    model = causalProblem(DAG("Z -> D, D -> Y, U -> D, U -> Y", unob="U"))
    counts = [900, 300, 100, 300, 300, 100, 300, 900]
    rows = np.repeat(list(product(range(2), repeat=3)), counts, axis=0)
    model.read_data(raw=pd.DataFrame(rows, columns=list("ZDY")))
    model.add_assumption(model.p("D(Z=0)=1&D(Z=1)=0"))
    c = "D(Z=0)=0&D(Z=1)=1"
    model.set_estimand(model.p(c+"&Y(D=1)=1") - model.p(c+"&Y(D=0)=1"), div=model.p(c))
    result = model.solve(ci=True, seed=42, verbose_result=False)
    assert result["inference"]["envelope"] == "fractional"
    reference = model.solve(verbose_result=False)
    for side in ("lb", "ub"):
        for kind in ("primal", "dual"):
            key = f"point {side} {kind}"
            assert result[key] == pytest.approx(.5)
            assert result[key] == pytest.approx(reference[key], abs=1e-6)

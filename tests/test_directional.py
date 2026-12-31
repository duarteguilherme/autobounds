"""Selection, Gaussian calibration and isolation of symbolic CI attempts."""
from importlib.util import find_spec
from itertools import product
from multiprocessing import active_children

import numpy as np
import pandas as pd
import pytest

from autobounds import DAG, UnsupportedModelError, causalProblem
from autobounds.workflows.directional import _intervals, _select

requires_cdd = pytest.mark.skipif(
    find_spec("cdd") is None, reason="requires symbolic extra")


def problem(counts=(30, 20, 20, 30), *, experimental=False):
    model = causalProblem(DAG("D -> Y"))
    raw = pd.DataFrame(np.repeat(list(product(range(2), repeat=2)), counts, axis=0),
                       columns=["D", "Y"])
    model.read_data(raw=raw, do=["D"] if experimental else [])
    model.set_ate("D", "Y")
    return model


@requires_cdd
@pytest.mark.parametrize("experimental", [False, True])
def test_auto_matches_normal_risk_difference(experimental, capsys):
    model = problem(experimental=experimental)
    result = model.solve(ci=True, nsamples=50000, seed=42)
    assert result["ci method"] == "directional_delta"
    message = capsys.readouterr().out
    assert "300 seconds" in message and "Fang–Santos" in message
    assert result["sample size n"] == 100
    assert result["inference"]["uniform_coverage_guaranteed"] is False
    se = np.sqrt(2*.24/50)
    for side in ("lb", "ub"):
        for kind in ("primal", "dual"):
            assert result[f"point {side} {kind}"] == pytest.approx(.2)
    assert result["2.5% lb bounds"] == pytest.approx(.2-1.96*se, abs=.004)
    assert result["97.5% ub bounds"] == pytest.approx(.2+1.96*se, abs=.004)


def test_ties_keep_both_slopes_and_use_correlated_draws():
    envelope = dict(counts=[[50, 50]], lower=[[0, 1, 0], [0, 0, 1], [-2, 1, 0]],
                    upper=[[1, 0, 0]])
    result = _intervals(envelope, 50000, 3, 2.)
    # max(Z,-Z) has a half-normal law with scale .05.
    assert result["inference"]["selected_lower"] == 2
    assert result["2.5% lb bounds"] == pytest.approx(.5-.05*2.2414, abs=.003)
    assert result["99% ub bounds"] == 1
    assert _intervals(envelope, 50000, 3, 2.) == result
    assert len(_select(envelope["lower"], [[51, 49]], 2.)[1]) == 2
    assert len(_select(envelope["lower"], [[90, 10]], 2.)[1]) == 1


def test_worker_timeout_stops_search_and_reports_fallback(capsys):
    before = {p.pid for p in active_children()}
    result = problem().solve(ci=True, symbolic_timeout=.001, nsamples=3, seed=4)
    assert result["ci method"] == "recentered_subsampling"
    assert "exceeded" in result["inference"]["symbolic_fallback"]
    assert "Using numerical subsampling" in capsys.readouterr().out
    assert {p.pid for p in active_children()} <= before


def test_empty_cells_route_to_subsampling_and_quiet_suppresses_progress(capsys):
    result = problem([50, 0, 20, 30]).solve(ci=True, seed=20, nsamples=3,
                                           verbose_result=False)
    assert "empty cells" in result["inference"]["symbolic_fallback"]
    assert capsys.readouterr().out == ""


@requires_cdd
def test_iv_symbolic_success_and_compatibility_check():
    graph = DAG("Z -> D, D -> Y, U -> D, U -> Y", unob="U")
    model = causalProblem(graph)
    rows = np.repeat(list(product(range(2), repeat=3)), [50, 25, 20, 5, 45, 20, 31, 4], axis=0)
    model.read_data(raw=pd.DataFrame(rows, columns=list("ZDY")))
    model.set_ate("D", "Y")
    result = model.solve(ci=True, verbose_result=False, seed=42)
    assert result["point lb dual"] == pytest.approx(-.45)
    assert result["point ub dual"] == pytest.approx(.44)
    assert result["inference"]["total_lower"] == 8
    model.add_assumption(model.p("D(Z=0)=1&D(Z=1)=0"))
    assert result["empirically_compatible"] is True
    with pytest.warns(UserWarning, match="No statistical test.*Ablation") as caught:
        result = model.solve(ci=True, verbose_result=False, seed=42)
    assert len(caught) == 1
    assert result["empirically_compatible"] is False
    assert result["inference"]["model_test_performed"] is False
    assert result["inference"]["compatibility_violations"]["inequalities"] > 0
    assert result["ci method"] == "directional_delta"
    assert np.isfinite(result["2.5% lb bounds"])
    assert np.isfinite(result["97.5% ub bounds"])


def test_explicit_method_and_budget_errors():
    m = problem()
    with pytest.raises(ValueError, match="symbolic_timeout"):
        m.solve(ci=True, symbolic_timeout=-1)
    with pytest.raises(UnsupportedModelError, match="disabled"):
        m.solve(ci=True, ci_method="directional_delta", symbolic_timeout=0)
    with pytest.raises(ValueError, match="conflict"):
        m.solve(ci=True, ci_method="directional_delta", subsample_size=10)


@requires_cdd
def test_crossed_symbolic_estimates_are_reported_without_reordering(capsys):
    model = causalProblem(DAG("D -> Y"))
    raw = pd.DataFrame({"Y": [0] * 49 + [1] * 51})
    model.read_data(raw=raw, do="D=1")
    control = model.p("Y(D=0)=1")
    model.add_assumption(control, ">=", model.p("Y(D=1)=1"))
    model.add_assumption(control, "<=", .5)
    model.set_estimand(control)
    with pytest.warns(UserWarning, match="lower endpoint exceeds"):
        result = model.solve(ci=True, ci_method="directional_delta", seed=42)
    assert "Symbolic endpoint estimates" in capsys.readouterr().out
    assert result["inference"]["compatibility_violations"]["crossed_endpoints"]
    assert result["point lb dual"] == pytest.approx(.51)
    assert result["point ub dual"] == pytest.approx(.5)
    assert result["2.5% lb bounds"] < result["97.5% ub bounds"]


@requires_cdd
def test_empirical_equality_violation_keeps_symbolic_inference():
    model = causalProblem(DAG("D -> Y"))
    for k in (49, 51):
        model.read_data(raw=pd.DataFrame({"Y": [1]*k + [0]*(100-k)}), do="D=1")
    model.set_estimand(model.p("Y(D=1)=1"))
    with pytest.warns(UserWarning, match="Sampling variation"):
        result = model.solve(ci=True, seed=42, verbose_result=False)
    assert result["inference"]["compatibility_violations"]["equalities"] > 0
    assert result["empirically_compatible"] is False

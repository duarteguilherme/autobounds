"""Regression checks for weaker assumptions in corrected subsampling."""
from itertools import product

import numpy as np
import pandas as pd
import pytest

from autobounds import DAG, causalProblem
from autobounds.workflows.iis_subsampling import DECLARATIONS, retry_bounds


def iv(mode="auto"):
    graph = DAG("Z -> D, D -> Y, U -> D, U -> Y", unob="U")
    graph.order = list("ZDY")
    model = causalProblem(graph, response_formulation=mode)
    model.add_assumption(model.p("D(Z=0)=1&D(Z=1)=0"))
    return model


def table(counts):
    rows = np.repeat(list(product(range(2), repeat=3)), counts, axis=0)
    return pd.DataFrame(rows, columns=list("ZDY"))


compatible = table([50, 25, 20, 5, 45, 20, 25, 10])
reversal = table([50, 25, 20, 5, 45, 20, 31, 4])


def retry(model, raw):
    clean = model._replay_workflow._prepare_replay_context(exclude=DECLARATIONS)
    bounder = clean["prototype"]
    bounder.load_data(raw=raw)
    bounder.set_ate("D", "Y")
    report = dict(dropped=[], conflicts=[])
    result = retry_bounds(bounder, model._operation_log, [None, None], 5, report)
    return result, report


@pytest.mark.parametrize("mode", ["full", "marginal"])
def test_reversal_restores_defiers_and_keeps_observed_probabilities(mode):
    model = iv(mode)
    model.add_constraint(model.p("D(Z=0)=1"), "<=", model.p("D(Z=0)=1") + 1)
    result, report = retry(model, reversal)
    assert report["dropped"] == [1]
    for kind in ("dual", "primal"):
        assert result[f"point lb {kind}"] == pytest.approx(-.45)
        assert result[f"point ub {kind}"] == pytest.approx(.44)


def test_protected_conflict_cannot_be_repaired():
    raw = table([95, 1, 2, 2, 1, 95, 2, 2])
    result, report = retry(iv(), raw)
    assert report["status"] == "protected_conflict"
    assert np.isnan(result["point lb dual"])


def test_repeat_iis_until_all_conflicts_resolved():
    model = iv()
    model.set_p_to_zero(model.p("D(Z=0)=1"))
    result, report = retry(model, reversal)
    assert sorted(report["dropped"]) == [1, 2]
    assert result["point ub dual"] == pytest.approx(.44)


def test_default_repairs_draws_without_changing_full_sample(capsys):
    model = iv()
    model.read_data(raw=compatible)
    model.set_ate("D", "Y")
    with pytest.warns(UserWarning, match="used relaxed assumptions") as record:
        result = model.solve(ci=True, nsamples=5, rep_seeds=range(5), ci_workers=2,
                             subsample_size=80, verbose_result=False)
    assert len(record) == 1
    assert "iis_diagnostics" in str(record[0].message)
    assert capsys.readouterr().out == ""
    assert result["failure_policy"] == "iis"
    assert result["finite population correction"]
    assert result["fallback_draws"] > 0
    assert result["unresolved_draws"] == 0
    assert result["point lb dual"] == pytest.approx(-.4)
    assert result["point ub dual"] == pytest.approx(.5)
    assert all(d["solves"][0]["dropped"] == [1] for d in result["iis_diagnostics"])


def test_full_sample_reversal_stops_before_subsampling():
    model = iv()
    model.read_data(raw=reversal)
    model.set_ate("D", "Y")
    with pytest.raises(RuntimeError, match="Full sample"):
        model.solve(ci=True, ci_method="recentered_subsampling", nsamples=2, verbose_result=False)


def test_unresolved_count_against_each_tail(monkeypatch):
    model = iv()
    model.read_data(raw=compatible)
    model.set_ate("D", "Y")

    def draw(self, rep_seed, **kwargs):
        return (np.nan, np.nan, 200, 80) if not rep_seed else (-.4, .5, 200, 80)

    monkeypatch.setattr(causalProblem, "_run_subsampling_replication", draw)
    options = dict(ci=True, nsamples=40, rep_seeds=range(40), verbose_result=False)
    with pytest.warns(UserWarning, match="counted against both confidence tails"):
        result = model.solve(**options)
    assert result["unresolved_draws"] == 1
    assert result["2.5% lb bounds"] == pytest.approx(-.4)
    assert result["97.5% ub bounds"] == pytest.approx(.5)
    assert result["1% lb bounds"] == -1
    assert result["99% ub bounds"] == 1
    with pytest.warns(UserWarning, match="discarded"):
        legacy = model.solve(**options, failure_policy="discard")
    assert legacy["1% lb bounds"] == pytest.approx(-.4)


def test_graph_independence_is_protected_even_when_every_draw_fails():
    graph = DAG()
    graph.add_v("D")
    graph.add_v("Y")
    graph.get_top_order()
    model = causalProblem(graph)
    raw = pd.DataFrame(dict(D=[0, 0, 1, 1] * 10, Y=[0, 1, 0, 1] * 10))
    model.read_data(raw=raw)
    model.set_ate("D", "Y")
    with pytest.warns(UserWarning, match="2 of 2 subsamples failed"):
        result = model.solve(ci=True, nsamples=2, rep_seeds=[1, 2],
                             subsample_size=13, verbose_result=False)
    assert result["point lb dual"] == result["point ub dual"] == 0
    assert result["unresolved_draws"] == 2
    assert result["fallback_draws"] == 0
    assert result["2.5% lb bounds"] == -1
    assert result["97.5% ub bounds"] == 1


def test_stratified_draw_reports_relaxations_by_stratum():
    model = iv()
    raw = pd.concat([compatible.assign(X=i) for i in range(2)], ignore_index=True)
    model.read_data(raw=raw, covariates=["X"])
    model.set_ate("D", "Y")
    with pytest.warns(UserWarning, match="used relaxed assumptions"):
        result = model.solve(ci=True, nsamples=1, rep_seeds=[1],
                             subsample_size=160, verbose_result=False)
    solves = result["iis_diagnostics"][0]["solves"]
    assert {s["stratum"]["X"] for s in solves} == {0, 1}
    assert sorted(s["status"] for s in solves) == ["feasible", "relaxed"]


def test_conflict_tie_retains_earlier_declaration():
    model = causalProblem(DAG("Z -> D, D -> Y, U -> D, U -> Y", unob="U"))
    treated = model.p("Y(D=1)=1")
    model.add_assumption(treated, ">=", .4)
    model.add_assumption(treated + model.p("D(Z=0)=1"), "<=", .64)
    result, report = retry(model, compatible)
    assert report["conflicts"] == [[1, 2]]
    assert report["dropped"] == [2]
    assert result["point lb dual"] == pytest.approx(-.1)


def test_conservative_strata_policy_does_not_relax_infeasible_draw():
    model = iv()
    raw = pd.concat([compatible.assign(X=i) for i in range(2)], ignore_index=True)
    model.read_data(raw=raw, covariates=["X"])
    model.set_ate("D", "Y")
    with pytest.warns(UserWarning, match="counted against both"):
        result = model.solve(ci=True, nsamples=1, rep_seeds=[1], subsample_size=160,
                             failure_policy="conservative", verbose_result=False)
    assert result["fallback_draws"] == 0
    assert result["unresolved_draws"] == 1
    assert result["iis_diagnostics"] == []
    assert (result["2.5% lb bounds"], result["97.5% ub bounds"]) == (-1., 1.)

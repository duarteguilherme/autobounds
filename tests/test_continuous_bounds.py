"""Endpoint bounds for a bounded continuous response coarsened to a fixed grid."""

import numpy as np
import pandas as pd
import pytest

from autobounds import DAG, causalProblem


def make_problem(**options):
    return causalProblem(DAG("D -> Y"), continuous_outcome="Y", **options)


def check_bounds(out, lower, upper):
    for kind in ("primal", "dual"):
        assert out[f"point lb {kind}"] == pytest.approx(lower, abs=1e-5)
        assert out[f"point ub {kind}"] == pytest.approx(upper, abs=1e-5)


@pytest.mark.parametrize("source", ["load_data", "read_data"])
def test_fixed_edges_contain_actual_effect_and_include_final_endpoint(source):
    raw = pd.DataFrame(dict(D=[0, 0, 1, 1], Y=[0., 1., 4., 10.]))
    model = make_problem(bin_edges=[0, 1, 4, 10])
    getattr(model, source)(raw=raw)
    model.set_ate("D", "Y")
    result = model.solve(verbose_result=False, theta=-1)
    assert model._operation_log[0]["kwargs"]["raw"].Y.tolist() == [0, 1, 2, 2]
    assert raw.Y.tolist() == [0, 1, 4, 10]
    assert result["continuous_method"] == "joint"
    assert result["continuous_bins"] == 3
    assert result["outcome_range"] == [0, 10]
    assert result["bin_edges"] == [0, 1, 4, 10]
    assert result["outcome_interpretation"] == "outer_bounds"
    check_bounds(result, 4 - (1+4)/2, 10 - (0+1)/2)


def test_fixed_grid_keeps_empty_bins_even_with_constant_observations():
    model = make_problem(outcome_range=(-10, 10), continuous_bins=5)
    model.set_ate("D", "Y")
    model.read_data(pd.DataFrame({"D": [0, 1], "Y": [1., 1.]}))
    out = model.solve(verbose_result=False, theta=-1)
    assert out["bin_edges"] == [-10, -6, -2, 2, 6, 10]
    check_bounds(out, -4, 4)


def test_joint_respects_restrictions_linking_both_outcome_means():
    # The observed outcomes lie in bin 0. Missing potential outcomes allow
    # either arm's upper-bin mass to range from 0 to .5, but they must agree.
    for method, width in [("joint", 1), ("conservative", 1.5)]:
        problem = causalProblem(DAG("D -> Y, U -> D, U -> Y", unob="U"),
                                continuous_outcome="Y", bin_edges=[0, 1, 2],
                                continuous_method=method)
        problem.read_data(pd.DataFrame({"D": [0, 1], "Y": [.1, .2]}))
        problem.add_assumption(problem.p("Y(D=1)=1") - problem.p("Y(D=0)=1"), "==", 0)
        problem.set_ate("D", "Y")
        check_bounds(problem.solve(verbose_result=False, theta=-1), -width, width)


def test_ties_never_split_or_depend_on_row_order():
    raw = pd.DataFrame(dict(D=[0, 1]*10, Y=[0]*13 + [1]*3 + [2, 3, 4, 5]))
    assignments = []
    for frame in (raw, raw.sample(frac=1, random_state=8)):
        model = make_problem()
        model.read_data(frame)
        codes = model._operation_log[-1]["kwargs"]["raw"].Y
        assert codes.groupby(frame.Y).nunique().eq(1).all()
        assignments.append(codes.sort_index())
    pd.testing.assert_series_equal(*assignments)


def test_midpoint_is_explicitly_an_approximation_with_fixed_support():
    raw = pd.DataFrame(dict(D=[0, 1, 0, 1], Y=[0, 1, 10, 11]))
    for method in ("midpoint", "joint", "ymax_ymin"):
        model = make_problem(continuous_method=method, bin_edges=[0, 5, 11])
        model.set_ate("D", "Y")
        model.read_data(raw)
        out = model.solve(verbose_result=False, theta=-1)
        if method == "midpoint":
            assert out["outcome_interpretation"] == "midpoint_approximation"
            check_bounds(out, 0, 0)
        else:
            check_bounds(out, -5.5, 5.5)


@pytest.mark.parametrize("options", [
    dict(bin_edges=[0, 1, 1]), dict(bin_edges=[0, 2, 1]),
    dict(outcome_range=(3, 1)), dict(outcome_range=(0, np.inf)),
    dict(continuous_bins=3, bin_edges=[0, 1, 2]),
    dict(bin_edges=[0, 1, 2], outcome_range=(0, 3)), dict(continuous_method="joint"),
])
def test_invalid_grid_is_rejected(options):
    with pytest.raises(ValueError):
        make_problem(**options)


@pytest.mark.parametrize("bad", [-.1, 2.1, np.nan, np.inf])
def test_invalid_observation_cannot_be_clipped_or_dropped(bad):
    problem = make_problem(outcome_range=(0, 2), continuous_bins=2)
    with pytest.raises(ValueError):
        problem.read_data(pd.DataFrame(dict(D=[0, 1], Y=[1., bad])))
    assert not problem._operation_log


def test_fixed_range_with_large_offset_and_boolean_outcome_mode():
    origin = 1e9
    model = causalProblem(DAG("D -> Y"), continuous_outcome=True,
                          outcome_range=(origin, origin + 6), continuous_bins=3)
    model.set_ate("D", dep="Y")
    model.read_data(pd.DataFrame(dict(D=[0, 1], Y=[origin, origin + 6])))
    check_bounds(model.solve(verbose_result=False, theta=-1), 2, 6)


@pytest.mark.parametrize("source", ["read_data", "load_data", "summary"])
def test_threshold_children_recode_each_source_without_mutating_original(source):
    raw = pd.DataFrame({"D": [0, 0, 0, 1, 1, 1], "Y": [0, 0, 1, 1, 2, 2]})
    problem = causalProblem(DAG("D -> Y"), number_values={"Y": 3})
    if source == "summary":
        summary = raw.value_counts(normalize=True).rename("prob").reset_index()
        problem.load_data(summary=summary)
    else:
        getattr(problem, source)(raw=raw)
    problem.set_ate("D", "Y")
    for direction, expected in [("leq", -2/3), ("geq", 2/3)]:
        out = problem.solve_discrete_outcome_thresholds(
            "D", "Y", direction=direction, verbose_result=False, theta=-1)
        assert out["support"] == [0, 1, 2]
        for result in out["results"].values():
            check_bounds(result, expected, expected)
    check_bounds(problem.solve(verbose_result=False, theta=-1), 4/3, 4/3)

"""Behavior and solver parity for automatic population-table loading."""
from fractions import Fraction

import pandas as pd
import pytest

from autobounds import Bounder, DAG, UnsupportedModelError, causalProblem
from examples.rectangular_identification import adjustment, fixture, front_door, napkin


def table(masses):
    return pd.DataFrame({"X": [0, 0, 1, 1], "Y": [0, 1, 0, 1], "prob": masses})


def assert_bounds(problem, lower, upper):
    results = problem.write_program().run_scip(verbose=False, theta=-1, maxtime=10)
    for endpoint, value in zip(results[:2], (lower, upper)):
        for key in ("primal", "dual"):
            assert endpoint[key] == pytest.approx(value, abs=1e-6)


@pytest.mark.parametrize("design", [adjustment, front_door, napkin])
def test_default_recovers_formula_and_solves_full_program(design):
    graph, data, reference = fixture(design)
    problem = causalProblem(graph)
    problem.load_data(data)
    assert problem.last_formulation == "rectangular"
    problem.set_ate("X", "Y")
    program = problem.write_program()
    reduced = program.linearize().model
    assert reduced.objective.degree == 0
    assert reduced.objective.constant == reference
    if design is napkin:
        assert not program.compile().is_linear
    assert_bounds(problem, float(reference), float(reference))


@pytest.mark.parametrize("linearize", [False, True])
@pytest.mark.parametrize("design", [front_door, napkin])
def test_constant_objective_cannot_hide_contradictory_assumption(design, linearize):
    graph, data, reference = fixture(design)
    problem = Bounder(graph)
    problem.set_ate("X", "Y")
    problem.load_data(data)
    problem.add_constraint(problem.p("Y(X=1)=1") - problem.p("Y(X=0)=1"), "<=")
    program = problem.write_program()
    assert program.linearize().model.objective.constant == reference > 0
    result = program.run_scip(verbose=False, maxtime=10, linearize=linearize)
    assert [end["end"] for end in result[:2]] == [0, 0]


@pytest.mark.parametrize("method", ["joint", "auto"])
@pytest.mark.parametrize("case", ["confounding", "zero", "multilevel", "iv"])
def test_both_endpoint_bounds_by_formulation(method, case):
    if case == "confounding":
        problem = Bounder(DAG("X -> Y, U -> X, U -> Y", unob="U"))
        data = table([.3, .2, .1, .4])
        expected = (-.3, .7)
    elif case == "zero":
        problem = Bounder(DAG("X -> Y"))
        data = table([.75, .25, 0, 0])
        expected = (-.25, .75)
    elif case == "multilevel":
        problem = Bounder(DAG("X -> Y"), {"X": 3})
        data = pd.DataFrame({"X": [0, 0, 0, 1, 1, 2, 2], "Y": [0, 0, 1, 0, 1, 0, 1],
                             "prob": [.1, .1, .1, .1, .2, .3, .1]})
        expected = (-1/12, -1/12)
    else:
        problem = Bounder(DAG("Z -> X, X -> Y, U -> X, U -> Y", unob="U"))
        data = pd.concat([table([.125]*4).assign(Z=z) for z in (0, 1)], ignore_index=True)
        expected = (-.5, .5)
    problem.load_data(data, formulation=method)
    assert problem.last_formulation == ("rectangular" if method == "auto" else "joint")
    if case == "multilevel":
        problem.set_estimand(problem.p("Y(X=2)=1") - problem.p("Y(X=0)=1"))
    else:
        problem.set_ate("X", "Y")
    assert_bounds(problem, *expected)


@pytest.mark.parametrize("method", ["joint", "auto"])
def test_incompatible_marginals_and_multiple_loads(method):
    problem = Bounder(DAG("X -> Y"))
    problem.load_data(table([.25]*4), formulation=method)
    problem.load_data(pd.DataFrame({"X": [0, 1], "prob": [.3, .7]}), formulation=method)
    problem.set_ate("X", "Y")
    endpoints = problem.write_program().run_scip(verbose=False, maxtime=10)
    assert [end["end"] for end in endpoints[:2]] == [0, 0]


@pytest.mark.parametrize("case", ["raw", "cond", "do", "incomplete", "duplicate",
                                  "opt_out", "metadata", "projection"])
def test_fallback_is_identical_to_joint(case):
    graph = DAG("X -> M, M -> Y" if case == "projection" else "X -> Y")
    data = table([.3, .2, .1, .4])
    options = {"summary": data}
    if case == "raw":
        options = {"raw": data.drop(columns="prob")}
    elif case in ("cond", "do"):
        options = {"summary": table([.6, .4, .2, .8]), case: ["X"]}
    elif case == "incomplete":
        options["summary"] = data.iloc[:2]
    elif case == "duplicate":
        options["summary"] = data.iloc[[0, 0, 1, 1]]
    elif case == "opt_out":
        options["optimize"] = False
    elif case == "metadata":
        options["summary"] = data.assign(extra=1)
    models = []
    for method in ("auto", "joint"):
        problem = Bounder(graph)
        problem.load_data(**options, formulation=method)
        assert problem.last_formulation == "joint"
        problem.set_ate("X", "Y")
        models.append(problem.compile())
    assert models[0] == models[1]


def test_strict_modes_and_csv_replay(tmp_path):
    problem = causalProblem(DAG("X -> M, M -> Y"))
    with pytest.raises(UnsupportedModelError):
        problem.load_data(table([.25]*4), formulation="rectangular")
    with pytest.raises(ValueError, match="formulation"):
        problem.load_data(table([.25]*4), formulation="other")
    assert not problem._operation_log
    path = tmp_path / "summary.csv"
    table([.3, .2, .1, .4]).rename(columns={"Y": "M"}).to_csv(path, index=False)
    problem.load_data(path)
    assert problem.last_formulation == "rectangular"
    assert problem._operation_log[-1]["kwargs"]["formulation"] == "auto"
    assert dict(problem.unconf_first_nodes)["X0"] == Fraction(1, 2)


def test_excluding_a_whole_unobserved_district_is_infeasible():
    problem = Bounder(DAG("X -> Y"))
    problem.set_p_to_zero(["Y00", "Y01", "Y10", "Y11"])
    problem.load_data(pd.DataFrame({"X": [0, 1], "prob": [.5, .5]}))
    problem.set_ate("X", "Y")
    bounds = problem.write_program().run_scip(verbose=False, maxtime=10)
    assert [endpoint["end"] for endpoint in bounds[:2]] == [0, 0]


def test_nonrectangular_projection_keeps_causal_bounds():
    problem = Bounder(DAG("X -> M, M -> Y"))
    problem.load_data(table([.3, .2, .1, .4]))
    assert problem.last_formulation == "joint"
    problem.set_ate("X", "Y")
    assert_bounds(problem, .4, .4)


@pytest.mark.parametrize("method", ["joint", "auto"])
def test_partial_cells_do_not_fix_marginals(method):
    problem = Bounder(DAG("X -> Y"))
    problem.load_data(table([.2, .3, .2, .3]).iloc[[0, 3]], formulation=method)
    assert problem.last_formulation == "joint"
    assert not problem.unconf_first_nodes
    problem.load_data(pd.DataFrame({"X": [0, 1], "prob": [.5, .5]}), formulation=method)
    problem.set_ate("X", "Y")
    assert_bounds(problem, 0, 0)


def test_invalid_root_total_cannot_disappear_in_substitution():
    problem = Bounder(DAG("X -> Y"))
    problem.load_data(pd.DataFrame({"X": [0, 1], "prob": [.6, .7]}))
    problem.set_ate("X", "Y")
    bounds = problem.write_program().run_scip(verbose=False, maxtime=10)
    assert [endpoint["end"] for endpoint in bounds[:2]] == [0, 0]

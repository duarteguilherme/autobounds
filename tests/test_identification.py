"""Point identification must preserve support and feasibility."""
from fractions import Fraction as F
from itertools import product

import pandas as pd
import pytest

from autobounds import Bounder, DAG, Parser, identify_ate
from autobounds.backends.scip import ScipBackend
from examples.rectangular_identification import adjustment, fixture, front_door, napkin


def joint(names, masses):
    cells = product((0, 1), repeat=len(names))
    return pd.DataFrame([(*key, F(p)) for key, p in zip(cells, masses)],
                        columns=[*names, "prob"])


@pytest.mark.parametrize("design", [adjustment, front_door])
def test_graph_rules_avoid_response_enumeration_and_scip(monkeypatch, design):
    def forbidden(*args, **kwargs):
        pytest.fail("Graphical identification should skip model construction")

    monkeypatch.setattr(Bounder, "__init__", forbidden)
    monkeypatch.setattr(Parser, "__init__", forbidden)
    monkeypatch.setattr(ScipBackend, "build_model", forbidden)
    graph, data, truth = fixture(design)
    formula = identify_ate(graph, "X", "Y")
    assert formula.status == "formula" and formula.value is None
    result = identify_ate(graph, "X", "Y", data.iloc[::-1, ::-1])
    assert result.status == "identified" and result.exact
    assert result.value == truth and result.formula == formula.formula
    assert result.compatibility == "compatible"
    if design is adjustment:
        assert result.risks == (F(3, 10), F(1, 2))
        assert result.adjustment == ("W",)
        assert dict(result.support) == {(0, 0): F(2, 5), (1, 0): F(1, 10),
                                        (0, 1): F(1, 10), (1, 1): F(2, 5)}


def test_unequal_weights_and_effects():
    graph = adjustment()[0]
    table = joint("WXY", [F(n, 16) for n in [2, 0, 0, 2, 3, 3, 3, 3]])
    assert identify_ate(graph, "X", "Y", table).value == F(1, 4)


def test_no_path_checks_factorization_even_with_zero_cells():
    graph = DAG("Y -> X, Y -> W")
    table = joint("YXW", [F(1, 2), 0, 0, F(1, 2), 0, 0, 0, 0])
    result = identify_ate(graph, "X", "Y", table)
    assert result.status == "infeasible" and result.value is None
    table = joint("YXW", [1] + [0]*7)
    assert identify_ate(graph, "X", "Y", table).value == 0


def test_zero_stratum_and_missing_arm_are_distinct():
    graph = adjustment()[0]
    table = joint("WXY", [F(1, 2), 0, 0, F(1, 2), 0, 0, 0, 0])
    result = identify_ate(graph, "X", "Y", table)
    assert result.value == 1 and len(result.support) == 2
    table = joint("WXY", [F(1, 2), 0, 0, 0, 0, 0, 0, F(1, 2)])
    result = identify_ate(graph, "X", "Y", table)
    assert result.status == "unsupported" and result.value is None
    assert "P(X=0, W=1)" in result.reason


def test_front_door_requires_overlap_and_excludes_direct_edge():
    graph = front_door()[0]
    table = joint("XMY", [F(1, 2), 0, 0, 0, 0, 0, 0, F(1, 2)])
    assert identify_ate(graph, "X", "Y", table).status == "unsupported"
    graph = DAG("X -> M, M -> Y, X -> Y, U -> X, U -> Y", unob="U")
    assert identify_ate(graph, "X", "Y").status == "unresolved"


def test_randomization_and_float_label():
    table = joint("XY", [F(1, 4), F(1, 4), 0, F(1, 2)])
    table["prob"] = table.prob.astype(float)
    result = identify_ate(DAG("X -> Y"), "X", "Y", table)
    assert result.value == F(1, 2) and not result.exact


@pytest.mark.parametrize("error", ["Duplicate", "Complete", "Negative", "sum to one", "Invalid"])
def test_reject_malformed_joint(error):
    table = joint("XY", [F(1, 4)]*4)
    if error == "Duplicate":
        table.loc[1, "Y"] = 0
    elif error == "Complete":
        table = table.iloc[:-1]
    elif error == "Negative":
        table.loc[0, "prob"] = -1
    elif error == "Invalid":
        table.loc[0, "X"] = 2
    else:
        table.loc[0, "prob"] = 0
    with pytest.raises(ValueError, match=error):
        identify_ate(DAG("X -> Y"), "X", "Y", table)


def test_napkin_uses_one_feasibility_check(monkeypatch):
    builds = []
    original = ScipBackend.build_model

    def record(model, sense):
        builds.append(model.objective.degree)
        return original(model, sense)

    monkeypatch.setattr(ScipBackend, "build_model", record)
    graph, table, truth = fixture(napkin)
    result = identify_ate(graph, "X", "Y", table)
    assert result.method == "algebraic" and result.value == truth
    assert result.exact and result.steps == (("row_span", "3/10"),)
    assert not result.reason
    assert builds == [0]


def test_extra_constraints_and_free_nuisance_are_preserved():
    problem = Bounder(DAG("X -> Y"))
    problem.set_ate("X", "Y")
    assert problem.identify().status == "unresolved"
    problem.add_assumption(problem.p("Y(X=1)=1"), "==", F(1, 3))
    problem.add_assumption(problem.p("Y(X=0)=1"), "==", 0)
    assert problem.identify().value == F(1, 3)
    problem.add_assumption(problem.p("X=1"), ">=", F(3, 4))
    problem.add_assumption(problem.p("X=1"), "<=", F(1, 4))
    result = problem.identify()
    assert result.status == "infeasible" and result.value is None


def test_hidden_confounding_falls_back_to_original_bounds():
    graph = DAG("X -> Y, U -> X, U -> Y", unob="U")
    table = joint("XY", [F(1, 4)]*4)
    result = identify_ate(graph, "X", "Y", table, fallback="bounds")
    assert result.status == "unresolved" and result.value is None
    for endpoint, target in zip((result.bounds.lower, result.bounds.upper), (-.5, .5)):
        assert endpoint.primal == pytest.approx(target)
        assert endpoint.dual == pytest.approx(target)


def test_large_adjustment_avoids_an_exponential_response_vector():
    graph = adjustment()[0]
    table = pd.DataFrame(
        [(w, x, y, F(int(x == y), 80))
         for w, x, y in product(range(40), range(2), range(2))],
        columns=["W", "X", "Y", "prob"],
    )
    result = identify_ate(graph, "X", "Y", table, number_values={"W": 40})
    assert result.value == 1 and len(result.support) == 80


def test_incompatible_napkin_assumption_blocks_point():
    graph, table, _ = fixture(napkin)
    problem = Bounder(graph)
    problem.load_data(table)
    problem.set_ate("X", "Y")
    problem.add_assumption(problem.p("Y(X=1)=1"), "==", 0)
    result = problem.identify()
    assert result.status == "infeasible" and result.value is None


def test_unverified_feasibility_blocks_point(monkeypatch):
    class Interrupted:
        def hideOutput(self):
            pass

        def optimize(self):
            pass

        def getStatus(self):
            return "timelimit"

        def getNSols(self):
            return 0

    monkeypatch.setattr(ScipBackend, "build_model", lambda *args: Interrupted())
    graph, table, _ = fixture(napkin)
    result = identify_ate(graph, "X", "Y", table)
    assert result.status == "unresolved" and result.value is None
    assert "timelimit" in result.reason


def test_instrument_exclusion_alone_is_insufficient():
    graph = DAG("Z -> X, X -> Y, U -> X, U -> Y", unob="U")
    result = identify_ate(graph, "X", "Y", joint("ZXY", [F(1, 8)]*8))
    assert result.status == "unresolved" and result.value is None


def test_no_estimand_is_not_a_zero_effect():
    with pytest.raises(ValueError, match="Estimand"):
        Bounder(DAG("X -> Y")).identify()

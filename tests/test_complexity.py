"""Regression coverage for eager enumeration in issue #22."""
import numpy as np
import pytest

from autobounds import Bounder, DAG, Parser, causalProblem


def test_counts_match_enumeration_with_latent_components():
    dag = DAG("Z -> X, X -> Y, U -> X, U -> Y", unob="U")
    values = {"X": np.int64(3)}
    report = dag.complexity(values)
    assert report["functions"] == {"Z": 2, "X": 9, "Y": 8}
    assert report["components"] == {("Z",): 2, ("X", "Y"): 72}
    problem = Bounder(dag, values, max_parameters=74)
    assert problem.canModel is problem.Parser.canModel
    assert report["total_parameters"] == len(problem.parameters) == 74
    assert set(values) == {"X"}


def test_joint_component_budget_checked_before_any_enumeration(monkeypatch):
    # The component responsible for the largest allocation in issue #22.
    dag = DAG("V5 -> V7, V6 -> V7, U1 -> V7, U1 -> V19, "
              "V9 -> V19, V12 -> V19, V16 -> V19", unob="U1")
    values = {"V5": 3, "V7": 4, "V9": 4, "V12": 4}
    report = dag.complexity(values)
    assert report["functions"]["V19"] == 2**32
    assert report["components"][("V19", "V7")] == 2**44
    from importlib import import_module
    module = import_module("autobounds.canonicalModel")
    monkeypatch.setattr(module, "get_range_number_system",
                        lambda *_: pytest.fail("enumerated before budget check"))
    with pytest.raises(ValueError, match="V19, V7"):
        causalProblem(dag, values, response_formulation="full")
    problem = causalProblem(dag, values).get_bounder("default")
    assert problem.response_formulation == "marginal"
    problem.set_estimand(problem.p("V19(V9=0,V12=0,V16=0)=1"))
    assert len(problem.compile().variables) < 10


@pytest.mark.parametrize("constructor", [Parser, Bounder, causalProblem])
def test_parameter_budget_applies_to_total(constructor):
    dag = DAG("X -> Y")
    with pytest.raises(ValueError, match="6 parameters"):
        constructor(dag, max_parameters=5)
    constructor(dag, max_parameters=None)


def test_counts_avoid_integer_overflow_and_unbounded_exponents():
    dag = DAG("A -> Y, B -> Y")
    assert dag.complexity({"A": 8, "B": 8})["functions"]["Y"] == 2**64
    with pytest.raises(ValueError, match="Y alone"):
        dag.complexity({"A": 100000, "B": 100000})


def test_orchestrator_keeps_budget_for_new_and_child_problems():
    parent = causalProblem(DAG("X -> Y"), max_parameters=6)
    for create in (parent.new_bounder, parent._new_child_problem):
        with pytest.raises(ValueError, match="max_parameters=6"):
            create(DAG("X -> Y"), {"X": 3})

"""Cost selection must preserve exact response laws and feasibility."""
import pytest

from autobounds import Bounder, DAG
from autobounds.backends.scip import ScipBackend
from examples.five_level_mediation import mediation_data, natural_direct_effect


def endpoints(problem):
    model = problem.compile()
    values = []
    for sense in ("minimize", "maximize"):
        solver = ScipBackend.build_model(model, sense)
        solver.hideOutput()
        solver.setParam("limits/time", 5)
        solver.optimize()
        if solver.getStatus() == "infeasible":
            values.append(None)
        else:
            assert solver.getStatus() == "optimal"
            assert solver.getPrimalbound() == pytest.approx(solver.getDualbound(), abs=1e-6)
            values.append(solver.getPrimalbound())
    return values


def test_district_cost_selects_marginals_below_old_threshold():
    graph, data = mediation_data(3)
    for mode in ("auto", "full", "marginal"):
        p = Bounder(graph, {"M": 3}, response_formulation=mode)
        assert p.response_formulation == ("full" if mode == "full" else "marginal")
        p.load_data(data)
        p.set_estimand(natural_direct_effect(p))
        assert endpoints(p) == pytest.approx([-.25, .75])
        if mode == "auto":
            assert p.last_response_plan["parameters"] < 100
        p.add_assumption(p.p("M(X=0)=1"), "==", 0)
        assert endpoints(p) == [None, None]


def test_joint_event_cost_accounts_for_independent_district_products():
    nodes = "ABCDEFGHIJK"
    graph = DAG(", ".join(f"A -> {v}" for v in nodes[1:]))
    event = "&".join(f"{v}=1" for v in nodes)
    assert len(Bounder(graph, response_formulation="full").p(event)._event) == 1024
    p = Bounder(graph)
    assert p.response_formulation == "marginal"
    assert len(p.p(event)._event) == 1
    p.set_estimand(p.p(event))
    assert endpoints(p) == pytest.approx([0, 1])


def overlap_problem(**options):
    p = Bounder(DAG("A -> Y"), {"A": 8}, **options)
    first = p.p("Y(A=0)=1&Y(A=1)=1")
    second = p.p("Y(A=1)=1&Y(A=2)=1")
    p.set_estimand(first - second)
    return p


def test_query_cost_replans_after_new_assumptions_and_ignores_unused_queries():
    p = overlap_problem()
    p.p("&".join(f"Y(A={i})=1" for i in range(8)))
    assert endpoints(p) == pytest.approx([-1, 1])
    # Two overlapping pairs need fewer terms as one 8-cell table.
    assert p.last_response_plan == dict(formulation="marginal", parameters=10,
                                        cells=8, tables=1, equations=3, terms=15)
    p.add_assumption(p.p("Y(A=2)=1&Y(A=3)=1"), "==", 1)
    assert endpoints(p) == pytest.approx([-1, 0])
    # Three overlapping pairs now favor a tree of 4-cell tables.
    assert p.last_response_plan["tables"] == 3
    assert p.last_response_plan["cells"] == 12
    p.set_p_to_zero(p.p("Y(A=2)=1"))
    assert endpoints(p) == [None, None]


def test_budget_selects_smaller_alternative_before_allocating_tables():
    p = overlap_problem(max_parameters=8)
    assert endpoints(p) == pytest.approx([-1, 1])
    assert p.last_response_plan["tables"] == 2
    assert p.last_response_plan["parameters"] == 8
    with pytest.raises(ValueError, match="max_parameters=7"):
        overlap_problem(max_parameters=7).compile()


def test_dense_query_reuses_cell_without_charging_an_extra_parameter():
    p = Bounder(DAG("A -> Y"), {"A": 8}, max_parameters=256)
    p.set_estimand(p.p("&".join(f"Y(A={i})=1" for i in range(8))))
    assert endpoints(p) == pytest.approx([0, 1])
    assert p.last_response_plan["cells"] == p.last_response_plan["parameters"] == 256

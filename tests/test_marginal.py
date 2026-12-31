"""Test compatible response marginals against full response distributions."""
from itertools import product

import pandas as pd
import pytest

from autobounds import Bounder, DAG
from autobounds.backends.scip import ScipBackend
from examples.five_level_mediation import mediation_data, natural_direct_effect


def solve(problem):
    model = problem.compile()
    values = []
    for sense in ("minimize", "maximize"):
        solver = ScipBackend.build_model(model, sense)
        solver.hideOutput()
        solver.optimize()
        if solver.getStatus() == "infeasible":
            return None
        assert solver.getStatus() == "optimal"
        assert solver.getPrimalbound() == pytest.approx(solver.getDualbound(), abs=1e-6)
        values.append(solver.getPrimalbound())
    return values


@pytest.mark.parametrize("formulation", ["joint", "auto", "rectangular"])
@pytest.mark.parametrize("monotone", [False, True])
def test_mediation_uses_ordinary_assumptions(formulation, monotone):
    graph, data = mediation_data(3)
    answers = []
    for mode in ("full", "marginal"):
        p = Bounder(graph, {"M": 3}, response_formulation=mode)
        p.load_data(data, formulation=formulation)
        if monotone:
            for i in range(3):
                for j in range(i):
                    p.set_p_to_zero(p.p(f"M(X=0)={i}&M(X=1)={j}"))
        p.set_estimand(natural_direct_effect(p))
        answers.append(solve(p))
    assert answers[1] == pytest.approx(answers[0])
    assert answers[1] == pytest.approx([.5, .5] if monotone else [-.25, .75])


def test_cycle_requires_joint_extension_even_with_consistent_pair_margins():
    # Three binary responses cannot all differ. Each pair separately can
    # disagree with probability one and have both marginals uniform.
    for mode in ("marginal", "full"):
        p = Bounder(DAG("A -> B"), {"A": 3}, response_formulation=mode)
        for i in range(3):
            p.add_assumption(p.p(f"B(A={i})=1"), "==", .5)
            for y in (0, 1):
                p.set_p_to_zero(p.p(f"B(A={i})={y}&B(A={(i + 1) % 3})={y}"))
        p.set_estimand(p.p("B(A=1)=1"))
        assert solve(p) is None


def test_sharp_cross_world_bounds_across_bags_and_recompilation():
    for mode in ("marginal", "full"):
        p = Bounder(DAG("A -> B"), {"A": 4}, response_formulation=mode)
        for i in range(3):
            for y in (0, 1):
                p.set_p_to_zero(p.p(f"B(A={i})={y}&B(A={i+1})={1-y}"))
        p.add_assumption(p.p("B(A=0)=1"), "==", .3)
        p.set_estimand(p.p("B(A=3)=1"))
        assert solve(p) == pytest.approx([.3, .3])
        p.add_assumption(p.p("B(A=3)=1"), "<=", .2)
        assert solve(p) is None


@pytest.mark.parametrize("mode", ["full", "marginal"])
def test_unobserved_ancestor_and_zero_support(mode):
    graph = DAG("Z -> D, D -> Y, U -> D, U -> Y", unob="U")
    data = pd.DataFrame([(0, 0, .4), (0, 1, .6), (1, 0, 0), (1, 1, 0)],
                        columns=["Z", "Y", "prob"])
    p = Bounder(graph, response_formulation=mode)
    p.load_data(data)
    assert p.last_formulation == "rectangular"
    p.set_estimand(p.p("Y(Z=1)=1") - p.p("Y(Z=0)=1"))
    assert solve(p) == pytest.approx([-.6, .4])


def test_multiple_districts_and_conditional_query():
    results = []
    for mode in ("full", "marginal"):
        p = Bounder(DAG("A -> B, B -> C"), response_formulation=mode)
        data = pd.DataFrame([(a, b, c, .125) for a, b, c in product(range(2), repeat=3)],
                            columns=["A", "B", "C", "prob"])
        p.load_data(data)
        p.set_estimand(p.p("C(A=1)=1", cond="B(A=0)=1"))
        results.append(solve(p))
    for result in results:
        assert result == pytest.approx([.5, .5])


def test_large_model_never_enumerates_full_types(monkeypatch):
    from autobounds.canonicalModel import canonicalModel
    monkeypatch.setattr(canonicalModel, "from_dag",
                        lambda *a, **kw: pytest.fail("full enumeration"))
    graph, data = mediation_data(10)
    p = Bounder(graph, {"M": 10}, response_formulation="marginal")
    p.load_data(data)
    p.set_estimand(natural_direct_effect(p))
    assert len(p.write_program().parameters) < 3000
    assert solve(p) == pytest.approx([-.25, .75])


def test_budget_applies_at_compilation_and_unused_queries_do_not_count():
    p = Bounder(DAG("X -> Y"), {"X": 32}, max_parameters=8,
                response_formulation="marginal")
    dense = p.p("&".join(f"Y(X={i})=1" for i in range(32)))
    p.set_estimand(p.p("Y(X=0)=1"))
    assert solve(p) == pytest.approx([0, 1])
    p.add_assumption(dense, "<=", .2)
    with pytest.raises(ValueError, match="max_parameters=8"):
        p.compile()


@pytest.mark.parametrize("mode", ["full", "marginal"])
def test_independence_across_scopes_connected_only_through_bridge(mode):
    graph = DAG("U -> A, U -> B, V -> B, V -> C", unob="U,V")
    p = Bounder(graph, response_formulation=mode)
    assert p.response_formulation == mode
    p.add_assumption(p.p("A=1"), "==", .5)
    for i in range(2):
        p.set_p_to_zero(p.p(f"A={i}&B={1-i}"))
    p.set_estimand(p.p("C=1"))
    assert solve(p) == pytest.approx([0, 1])
    # A=B=C with nonconstant A violates independence, even though
    # no single event refers to both A and C.
    for i in range(2):
        p.set_p_to_zero(p.p(f"B={i}&C={1-i}"))
    assert solve(p) is None


@pytest.mark.parametrize("mode", ["full", "marginal"])
@pytest.mark.parametrize("cross_world", [True, False])
def test_pairwise_independent_parity_violates_vector_independence(mode, cross_world):
    edges = "U -> A, U -> B, V -> B, V -> C"
    if cross_world:
        graph = DAG(edges + ", X -> A", unob="U,V")
        first, second = "A(X=0)", "A(X=1)"
    else:
        graph = DAG(edges + ", U -> D", unob="U,V")
        first, second = "A", "D"
    p = Bounder(graph, response_formulation=mode)
    for i, j in product(range(2), repeat=2):
        pair = f"{first}={i}&{second}={j}"
        p.add_assumption(p.p(pair), "==", .25)
        p.set_p_to_zero(p.p(f"{pair}&C={1-(i ^ j)}"))
    p.set_estimand(p.p("C=1"))
    assert solve(p) is None


def test_reuse_query_on_fresh_bounder_without_shared_state():
    from autobounds import causalProblem
    graph, data = mediation_data(4)
    owner = causalProblem(graph, {"M": 4}, response_formulation="marginal")
    effect = natural_direct_effect(owner.get_bounder("default"))
    replay = owner.new_bounder()
    assert replay.response_formulation == "marginal"
    replay.load_data(data)
    replay.set_estimand(effect)
    assert solve(replay) == pytest.approx([-.25, .75])


def test_both_defaults_reduce_five_level_mediation_and_retain_conflicts():
    graph, data = mediation_data()
    p = Bounder(graph, {"M": 5})
    assert p.response_formulation == "marginal"
    p.load_data(data)
    assert p.last_formulation == "rectangular"
    p.set_estimand(natural_direct_effect(p))
    assert solve(p) == pytest.approx([-.25, .75])
    p.add_assumption(p.p("M(X=0)=1"), "==", 0)
    assert solve(p) is None


def test_auto_keeps_small_models_and_reselects_for_children():
    from autobounds import causalProblem
    owner = causalProblem(DAG("X -> Y"))
    primary = owner.get_bounder("default")
    assert primary.response_formulation == "full"
    assert "Y01" in primary.canModel.parameters
    large = owner.new_bounder(number_values={"X": 40})
    assert large.response_formulation == "marginal"
    large.set_estimand(large.p("Y(X=39)=1"))
    assert solve(large) == pytest.approx([0, 1])
    with pytest.raises(ValueError, match="response_formulation"):
        large.set_p_to_zero(["Y01"])


def test_auto_retains_independence_constraints_above_cutoff():
    graph = DAG("U -> A, U -> B, V -> B, V -> C, X -> A", unob="U,V")
    p = Bounder(graph, {"X": 40}, max_parameters=10)
    assert p.response_formulation == "marginal"
    p.add_assumption(p.p("A(X=39)=1"), "==", .5)
    p.add_assumption(p.p("C=1"), "==", .5)
    p.set_estimand(p.p("A(X=39)=1&C=1"))
    assert solve(p) == pytest.approx([.25, .25])
    assert p.last_response_plan["cells"] == 4


def test_independent_vector_budget_checked_before_materialization():
    graph = DAG("U -> A, U -> B, V -> B, V -> C, X -> A", unob="U,V")
    p = Bounder(graph, {"X": 40}, max_parameters=1000)
    for i in range(40):
        p.add_assumption(p.p(f"A(X={i})=1&B=1"), "<=", .5)
    p.set_estimand(p.p("B=1&C=1"))
    with pytest.raises(ValueError, match="Response scope exceeds max_parameters"):
        p.compile()


def test_auto_can_skip_even_unrepresentably_large_full_counts():
    graph = DAG("A -> Y, B -> Y")
    p = Bounder(graph, {"A": 10**9, "B": 100})
    assert p.response_formulation == "marginal"
    p.set_estimand(p.p("Y(A=32,B=57)=1"))
    assert solve(p) == pytest.approx([0, 1])


def test_many_independent_leaves_stop_at_scope_budget():
    roots = [f"U{i}" for i in range(35)]
    edges = [f"{u} -> B, {u} -> A{i}" for i, u in enumerate(roots)]
    graph = DAG(", ".join(edges), unob=",".join(roots))
    p = Bounder(graph, max_parameters=1000)
    for i in range(len(roots)):
        p.add_assumption(p.p(f"A{i}=1&B=1"), "<=", .5)
    p.set_estimand(p.p("B=1"))
    with pytest.raises(ValueError, match="Response scope exceeds max_parameters"):
        p.compile()

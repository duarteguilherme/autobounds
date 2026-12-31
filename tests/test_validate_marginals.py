"""A small deterministic subset of the generated response equivalence checks."""
import pytest

from examples.validate_marginals import (
    classify, compare, generate, substitute_linear_rows, validate,
)


@pytest.mark.parametrize("seed", [1, 3, 4, 6, 7, 9, 11, 94, 97, 100])
def test_generated_models_match_full_response_bounds(seed):
    row = validate((seed, 5, 0))
    assert row["status"] in {"optimal", "infeasible"}, row
    assert row["checked_events"] > 0
    assert row["witness_checked"] == (row["status"] == "optimal")


@pytest.mark.parametrize("seed", [444, 716, 1863, 2052, 2989])
def test_joint_witness_and_equivalent_reformulation(seed):
    # These joint equations produced spurious infeasibility in native SCIP.
    # Check them with exact arithmetic independently of solver presolve.
    info, build = generate(seed)
    assert info["conflict"] == "none"
    models = {}
    for mode in ("full", "marginal"):
        build(mode)
        models[mode] = substitute_linear_rows(build(mode, retry=True))
    result = compare(info, models, 5)
    assert result["status"] == "optimal", result


@pytest.mark.parametrize("seed", [4, 1158])
def test_diagnostic_substitution_preserves_certified_bounds(seed):
    info, build = generate(seed)
    models = {mode: build(mode) for mode in ("full", "marginal")}
    original = compare(info, models, 5) if seed == 4 else None
    if original:
        assert original["status"] == "optimal"
    for mode, model in models.items():
        models[mode] = substitute_linear_rows(model)
    reduced = compare(info, models, 5)
    assert reduced["status"] == "optimal"
    if not original:
        assert reduced["results"]["full"][0]["primal"] == pytest.approx(-.3)
        return
    for mode in models:
        for before, after in zip(original["results"][mode], reduced["results"][mode]):
            for key in ("primal", "dual"):
                assert before[key] == pytest.approx(after[key], abs=1e-6)


def test_unfinished_endpoints_and_matching_wrong_answers_do_not_pass():
    info = {"conflict": "none", "truth": .5}
    results = {mode: [dict(status="optimal", primal=y, dual=y) for y in (0, 1)]
               for mode in ("full", "marginal")}
    assert classify(info, results) == "optimal"
    results["full"][1]["dual"] = 1.01
    assert classify(info, results) == "bound_mismatch"
    results["full"][1] = {"status": "timelimit"}
    assert classify(info, results) == "timeout"
    for pair in results.values():
        pair[1] = dict(status="optimal", primal=.4, dual=.4)
    assert classify(info, results) == "witness_excluded"
    for pair in results.values():
        for endpoint in pair:
            endpoint["status"] = "infeasible"
    assert classify(info, results) == "status_mismatch"


@pytest.mark.parametrize("contradiction", [False, True])
def test_auto_matches_enumeration_above_selection_threshold(contradiction):
    from autobounds import Bounder, DAG

    graph = DAG("A -> Y, B -> Y, C -> Y")
    models = {}
    for mode in ("full", "auto"):
        p = Bounder(graph, {"A": 3}, response_formulation=mode)
        first = "Y(A=0,B=0,C=0)=1"
        second = "Y(A=2,B=1,C=1)=1"
        p.add_assumption(p.p(first), "==", .4)
        p.add_assumption(p.p(second), "==", .8)
        target = p.p(first + "&" + second)
        if contradiction:
            p.set_p_to_zero(target)
        p.set_estimand(target)
        models[p.response_formulation] = p.compile()
    assert set(models) == {"full", "marginal"}
    # Frechet bounds force at least .2 mass in the intersection.
    info = dict(conflict="intersection" if contradiction else "none", truth=.2)
    result = compare(info, models, 5)
    assert result["status"] == ("infeasible" if contradiction else "optimal")
    if not contradiction:
        for pair in result["results"].values():
            assert [end["primal"] for end in pair] == pytest.approx([.2, .4])


@pytest.mark.parametrize("seed", [0, 2, 4, 6, 11, 12])
def test_overlapping_latent_chains_match_all_response_modes(seed):
    row = validate((seed, 5, 0, True, True))
    assert row["status"] in {"optimal", "infeasible"}, row
    assert row["witness_checked"] == (row["status"] == "optimal")

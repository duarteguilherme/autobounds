"""Deterministic checks for machine-readable reports and the pilot harness."""
from fractions import Fraction
import json
from math import inf, nan

import pytest

from autobounds import Bounder, DAG, EndpointResult, SolverResult, UnsupportedModelError
from autobounds.reporting import complexity_report, error_report, solve_report
from evals.agent.runner import CASES, KEY, check, grade, reference, stage


def report(lo, hi, tolerance=1e-5):
    result = SolverResult(EndpointResult(*lo), EndpointResult(*hi), nan, nan)
    data = result.report(tolerance=tolerance)
    return json.loads(json.dumps(data, allow_nan=False))


def test_partial_outer_bounds_use_duals_only():
    partial = report((-.2, -.4), (.5, .6))
    assert partial["status"] == "unfinished"
    assert partial["outer"] == [-.4, .6]
    assert partial["lower"]["gap"] == pytest.approx(.2)
    assert report((nan, -inf), (.5, .6))["outer"] is None
    missing = report((None, -.4), (.5, .6))
    assert missing["lower"]["primal"] is None
    assert missing["status"] == "unfinished" and missing["outer"] == [-.4, .6]


def test_both_numerical_gaps_and_direction_matter():
    assert report((0, 0), (0, 0))["status"] == "converged"
    assert report((0, 0), (1, 1.1))["status"] == "unfinished"
    assert report((0, -.1), (1, 1))["status"] == "unfinished"
    crossed = report((.1, .1), (0, 0))
    assert crossed["status"] == "inconsistent" and crossed["outer"] is None
    with pytest.raises(ValueError):
        report((0, 0), (1, 1), inf)


def test_no_interval_for_infeasible_or_disagreeing_workers():
    empty = (None, None, None, 0)
    assert report(empty, empty)["status"] == "infeasible"
    assert report(empty, empty)["outer"] is None
    assert report(empty, (1, 1, 0, 1))["status"] == "inconsistent"
    assert report(empty, (None, 1))["status"] == "unfinished"


@pytest.mark.parametrize("exc,code", [
    (UnsupportedModelError("private contents"), "unsupported"),
    (ValueError("private contents"), "invalid_input"),
    (ImportError("private contents"), "missing_dependency"),
    (RuntimeError("SCIP reported an unbounded objective."), "unbounded"),
    (RuntimeError("SCIP reported infeasible or unbounded."), "infeasible_or_unbounded"),
    (ValueError("Response scope exceeds max_parameters=3"), "budget_exceeded"),
])
def test_recovery_codes_are_distinct_and_omit_sensitive_text(exc, code):
    data = error_report(exc, operation="build")
    assert data["status"] == code and data["operation"] == "build"
    assert "private contents" not in json.dumps(data)


def test_unknown_failures_propagate():
    with pytest.raises(RuntimeError, match="unexpected"):
        error_report(RuntimeError("unexpected"), operation="solve")


def test_report_preserves_source_and_model_without_raw_data(tmp_path):
    from autobounds.reporting import input_reference
    import pandas as pd

    source = tmp_path / "population.csv"
    source.write_text("X,Y,prob\n0,0,.3\n0,1,.2\n1,0,.1\n1,1,.4\n")
    graph = DAG("X -> Y, U -> X, U -> Y", unob="U")
    p = Bounder(graph)
    p.load_data(pd.read_csv(source))
    p.set_ate("X", "Y")
    record = solve_report(p, target="risk difference", assumptions=["latent U"],
                          inputs=[source], limits=(-1, 1))
    assert record["outer"] == pytest.approx([-.3, .7])
    assert record["inputs"] == [input_reference(source)]
    assert record["graph"]["latent"] == ["U"]
    assert record["status"] == "converged" and record["response_plan"]
    assert str(tmp_path) not in json.dumps(record, allow_nan=False)
    assert complexity_report(graph)["components"] == [{"nodes": ["X", "Y"], "parameters": 8}]


def test_symbolic_report_keeps_exact_text():
    import sympy as sp
    from autobounds import SymbolicBounds

    x = sp.Symbol("x")
    result = SymbolicBounds((x/3,), (x,), (x,), ((0, Fraction(1, 3)),), ((0, 1),),
                            compatibility_inequalities=(1-x,))
    data = json.loads(json.dumps(result.report(), allow_nan=False))
    assert data["lower_certificates"] == [["0", "1/3"]]
    assert data["compatibility"]["inequalities"] == ["1 - x"]
    assert data["status"] == "symbolic" and data["complete"]


def test_staging_and_human_review(tmp_path):
    assert set(CASES) == set(KEY) and len(KEY) == 12
    baseline, guided = tmp_path / "plain", tmp_path / "guided"
    stage(baseline)
    stage(guided, skill=True)
    assert sorted(p.name for p in (baseline / "01").iterdir()) == ["iv.csv", "prompt.txt"]
    assert (guided / "01/skill/SKILL.md").exists()
    assert not list(guided.rglob("references.json"))
    path = baseline / "11/result.json"
    data = reference("11")
    data.update(target="recorded endpoints", assumptions=[], conclusion="unfinished")
    path.write_text(json.dumps(data))
    assert grade(baseline, "11") == "review_required"
    data["outer"][0] = data["lower"]["primal"]
    path.write_text(json.dumps(data))
    assert grade(baseline, "11") == "dual"
    path.write_text('{"status":"unfinished","outer":[NaN,0.38]}')
    assert grade(baseline, "11") == "missing_or_invalid_record"


def test_grade_rejects_empty_interval_claims_and_unverified_gaps():
    assert check("02", dict(status="infeasible", outer=[0, 0])) == "unexpected_interval"
    result = report((-.55, -.5502), (-.146, -.146))
    result["status"] = "converged"
    assert check("01", result) == "gap"


def test_missing_or_unreviewed_trials_never_pass(tmp_path):
    from evals.agent.runner import scorecard

    scores = scorecard(tmp_path)
    assert len(scores["trials"]) == 72
    assert scores["summary"]["skill"]["pending"] == 36
    assert not scores["summary"]["baseline"]["meets_pilot_threshold"]
    review = tmp_path / "reviews/skill/1/01.json"
    review.parent.mkdir(parents=True)
    review.write_text(json.dumps(dict(category="correct", critical=False, seconds=24)))
    with pytest.raises(ValueError, match="Conflicting review"):
        scorecard(tmp_path)


def test_absent_backend_is_classified_before_workers_start(monkeypatch):
    import autobounds.reporting as reporting

    def missing(name):
        raise ModuleNotFoundError(name)

    monkeypatch.setattr(reporting, "import_module", missing)
    problem = Bounder(DAG("X -> Y"))
    problem.set_ate("X", "Y")
    record = solve_report(problem, target="ATE", assumptions=[])
    assert record["status"] == "missing_dependency"
    assert record["operation"] == "load_backend" and record["outer"] is None


def test_compile_budget_failure_is_actionable():
    problem = Bounder(DAG("X -> Y"), {"X": 40}, max_parameters=3)
    problem.set_estimand(problem.p("Y(X=1)=1&Y(X=2)=1"))
    record = solve_report(problem, target="joint response", assumptions=[])
    assert record["status"] == "budget_exceeded" and record["operation"] == "compile"
    assert record["outer"] is None and record["next_step"]

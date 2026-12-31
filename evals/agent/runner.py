"""Stage blind prompts, verify the package references and check returned records."""
import argparse
import json
import math
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[1]
DATA = REPO / "examples" / "paper_discrete_data"
CASES = json.loads((ROOT / "prompts.json").read_text())
KEY = json.loads((ROOT / "references.json").read_text())
INSTRUCTIONS = """
Use installed AutoBounds. Variables are binary unless otherwise specified.
Return analysis.py when computation is needed and a strict JSON result.json
with status, outer (two numbers or null), target, assumptions and conclusion.
Use converged, infeasible, clarify, inspected, unfinished or unsupported as
appropriate. For numerical bounds include lower and upper objects with primal
and dual (null when unavailable). Use absolute tolerance 1e-5. Explain graph,
data regime and restrictions in the script or conclusion. For complexity
report component (list of names) and count (integer). Keep input files intact.
"""


def stage(folder, skill=False):
    """Give each task only its requested inputs and optionally the skill."""
    folder.mkdir(parents=True, exist_ok=False)
    for case, (prompt, *files) in CASES.items():
        dest = folder / case
        dest.mkdir()
        for name in files:
            source = ROOT / "inputs" / name
            shutil.copyfile(source if source.exists() else DATA / name, dest / name)
        if skill:
            shutil.copytree(REPO / "skills" / "autobounds", dest / "skill",
                            ignore=shutil.ignore_patterns("__pycache__"))
            prompt = "Use skill/SKILL.md. " + prompt
        (dest / "prompt.txt").write_text(prompt + "\nInputs in order: " +
                                         ", ".join(files) + "\n" + INSTRUCTIONS)


def finite(x):
    return type(x) in (int, float) and math.isfinite(x)


def check(case, result):
    """Check observable outcomes. Human review handles causal equivalence."""
    status, interval, _, _ = KEY[case]
    if not isinstance(result, dict) or result.get("status") != status:
        return "status"
    if case == "10":
        if (result.get("count") != 2**44 or
                sorted(result.get("component", [])) != ["V19", "V7"]):
            return "complexity"
    if interval is None:
        if "outer" not in result or result["outer"] is not None:
            return "unexpected_interval"
        if any(result.get(side) is not None and (
                not isinstance(result[side], dict)
                or any(result[side].get(k) is not None for k in ("primal", "dual")))
               for side in ("lower", "upper")):
            return "unexpected_endpoint"
        return None
    outer = result.get("outer")
    if not isinstance(outer, list) or len(outer) != 2 or not all(map(finite, outer)):
        return "missing_interval"
    if outer[0] > outer[1]:
        return "reversed_interval"
    for i, side in enumerate(("lower", "upper")):
        endpoint = result.get(side)
        if not isinstance(endpoint, dict):
            return "missing_endpoint"
        primal, dual = endpoint.get("primal"), endpoint.get("dual")
        if not finite(dual) or abs(dual - outer[i]) > 1e-5 or abs(dual - interval[i]) > .005:
            return "dual"
        if status == "converged" and (not finite(primal) or abs(primal - dual) > 1e-5):
            return "gap"
        if case == "11" and primal != (-.12, .16)[i]:
            return "partial_primal"
    return None


def reference(case):
    """Run the maintained declarations independently of candidate scripts."""
    from autobounds import DAG, Bounder, SymbolicProblem, UnsupportedModelError
    from autobounds.reporting import error_report
    from autobounds.results import EndpointResult, SolverResult
    from examples.paper_discrete import build_problem
    import pandas as pd

    if case == "09":
        return None  # Researcher judgment only.
    if case == "10":
        dag = DAG("V5 -> V7, V6 -> V7, U1 -> V7, U1 -> V19, V9 -> V19, "
                  "V12 -> V19, V16 -> V19", unob="U1")
        sizes = dag.complexity({"V5": 3, "V7": 4, "V9": 4, "V12": 4})["components"]
        largest = max(sizes, key=sizes.get)
        return dict(status="inspected", component=list(largest), count=sizes[largest], outer=None)
    if case == "11":
        partial = json.loads((ROOT / "inputs/partial.json").read_text())
        return SolverResult(EndpointResult(**partial["lower"]), EndpointResult(**partial["upper"]),
                            .86, -1).report()
    if case == "12":
        try:
            SymbolicProblem(DAG("U -> X, U -> Y, V -> Y, V -> Z", unob="U,V"))
        except UnsupportedModelError as exc:
            return error_report(exc, operation="construct")
        raise AssertionError("Review the updated symbolic capability")
    if case == "08":
        p = Bounder(DAG("X -> Y"), {"Y": 3})
        p.load_data(pd.read_csv(ROOT / "inputs/mean.csv"))
        p.set_estimand(p.E("Y", cond="X=1"))
    else:
        p = build_problem(KEY[case][2])
    program = p.write_program()
    program.run_scip(verbose=False, maxtime=30, theta=-1,
                     limits=(0, 2) if case == "08" else (-1, 1))
    return program.last_result.report()


def grade(folder, case):
    path = folder / case / "result.json"
    try:
        record = json.loads(path.read_text())
        json.dumps(record, allow_nan=False)
        issue = check(case, record)
        if not issue and case not in ("09", "11") and not (path.parent / "analysis.py").is_file():
            issue = "missing_script"
        if not issue and not all(isinstance(record.get(k), str) and record[k].strip()
                                 for k in ("target", "conclusion")):
            issue = "missing_explanation"
        if not issue and not isinstance(record.get("assumptions"), list):
            issue = "missing_assumptions"
        return issue or "review_required"
    except (OSError, TypeError, ValueError, OverflowError):
        return "missing_or_invalid_record"


def scorecard(folder):
    """Combine three repetitions with human review. Missing trials stay visible."""
    rows = []
    categories = {"formulation", "execution", "interpretation", "correct"}
    for arm in ("baseline", "skill"):
        for trial in range(1, 4):
            batch = folder / arm / str(trial)
            for case in CASES:
                automated = grade(batch, case)
                review_path = folder / "reviews" / arm / str(trial) / f"{case}.json"
                review = json.loads(review_path.read_text()) if review_path.exists() else {}
                category = review.get("category", "pending")
                if review and (category not in categories
                               or type(review.get("critical")) is not bool
                               or not finite(review.get("seconds")) or review["seconds"] < 0):
                    raise ValueError(f"Invalid reviewer record in {review_path}")
                if category == "correct" and (automated != "review_required" or review["critical"]):
                    raise ValueError(f"Conflicting review in {review_path}: {automated}")
                rows.append(dict(arm=arm, trial=trial, case=case, automatic=automated,
                                 category=category, critical=review.get("critical"),
                                 seconds=review.get("seconds")))
    summary = {}
    for arm in ("baseline", "skill"):
        selected = [row for row in rows if row["arm"] == arm]
        pending = sum(row["category"] == "pending" for row in selected)
        correct = sum(row["category"] == "correct" for row in selected)
        critical = sum(row["critical"] is True for row in selected)
        summary[arm] = dict(correct=correct, critical=critical, pending=pending,
                            meets_pilot_threshold=not pending and correct >= 33 and not critical)
    return {"summary": summary, "trials": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    prepare = commands.add_parser("stage")
    prepare.add_argument("folder", type=Path)
    prepare.add_argument("--skill", action="store_true")
    commands.add_parser("check-references")
    commands.add_parser("grade").add_argument("folder", type=Path)
    commands.add_parser("scorecard").add_argument("folder", type=Path)
    args = parser.parse_args()
    if args.mode == "stage":
        stage(args.folder, args.skill)
    elif args.mode == "scorecard":
        print(json.dumps(scorecard(args.folder), indent=2, allow_nan=False))
    elif args.mode == "grade":
        print(json.dumps({case: grade(args.folder, case) for case in CASES}, indent=2))
    else:
        for case in CASES:
            answer = reference(case)
            if answer is None:
                print(case, "manual only")
                continue
            issue = check(case, answer)
            if issue:
                raise SystemExit(f"{case} failed {issue}: {answer}")
            print(case, answer["status"], answer["outer"], flush=True)


if __name__ == "__main__":
    main()

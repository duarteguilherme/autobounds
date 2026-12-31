import csv
import json
from pathlib import Path

from autobounds import DAG, causalProblem

HERE = Path(__file__).resolve().parent
DATA = HERE / "iv.csv"


def fit(direct=False, monotone=False):
    graph = DAG()
    edges = "Z -> X, X -> Y, U -> X, U -> Y"
    if direct:
        edges += ", Z -> Y"
    graph.from_structure(edges, unob="U")
    problem = causalProblem(graph)
    problem.load_data(summary=str(DATA))
    if monotone:
        problem.set_p_to_zero(problem.p("X(Z=0)=1&X(Z=1)=0"))
    problem.set_ate("X", "Y")
    return problem.solve(verbose_result=False)


def endpoints(solution):
    """Check agreement of optimal primal and dual values."""
    values = {}
    for side, name in (("lb", "lower"), ("ub", "upper")):
        primal = solution[f"point {side} primal"]
        dual = solution[f"point {side} dual"]
        assert abs(primal - dual) < 1e-8
        values[name] = primal
    return {"status": "optimal", **values}


def main():
    with DATA.open() as stream:
        rows = list(csv.DictReader(stream))
    rates = []
    for z in ("0", "1"):
        group = [row for row in rows if row["Z"] == z]
        rates.append(sum(float(row["prob"]) * int(row["X"]) for row in group)
                     / sum(float(row["prob"]) for row in group))
    # Under randomization the difference is complier share minus defier share.
    assert rates[1] < rates[0]
    original = endpoints(fit())
    restricted = fit(monotone=True)
    assert all(value != value for value in restricted.values())
    relaxed = endpoints(fit(direct=True))
    results = {
        "estimand": "P(Y=1 | do(X=1)) - P(Y=1 | do(X=0))",
        "treatment_rates_by_z": dict(zip(("0", "1"), rates)),
        "exclusion": original,
        "no_defiers": {
            "assumption": "X(1) >= X(0)",
            "status": "infeasible",
            "lower": None, "upper": None,
            "reason": "Treatment uptake falls with Z, contradicting randomization plus nondecreasing uptake.",
            "minimum_defier_share_from_uptake": rates[0] - rates[1]
        },
        "direct_effect_without_monotonicity": relaxed,
        "conclusion": "Exclusion implies a reduction in risk. No defiers is incompatible with these probabilities. Allowing a direct effect leaves the sign undetermined."
    }
    output = json.dumps(results, allow_nan=False, indent=2)
    (HERE / "results.json").write_text(output + "\n")
    print(output)


if __name__ == "__main__":
    main()

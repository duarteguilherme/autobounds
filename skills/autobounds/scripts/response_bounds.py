"""Risk difference with confounding and an explicit no-harm restriction."""
import json

import pandas as pd
from autobounds import Bounder, DAG
from autobounds.reporting import complexity_report, solve_report


def main():
    graph = DAG("A -> B, U -> A, U -> B", unob="U")
    counts = complexity_report(graph)
    table = pd.DataFrame({
        "A": [0, 0, 1, 1], "B": [0, 1, 0, 1],
        "prob": [.3, .2, .1, .4],
    })
    assert table.prob.sum() == 1 and table.prob.min() >= 0
    problem = Bounder(graph)
    problem.load_data(table)
    # Only impose this when the research question specifies no individual
    # decrease in the favorable outcome B under treatment.
    problem.set_p_to_zero(problem.p("B(A=0)=1&B(A=1)=0"))
    problem.set_ate("A", "B")
    result = solve_report(
        problem, target="P(B(1)=1) - P(B(0)=1) in the population",
        assumptions=["U jointly affects A and B", "B(1) >= B(0)"],
        inputs=[__file__], limits=(-1, 1),
    )
    result["full_complexity"] = counts
    print(json.dumps(result, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()

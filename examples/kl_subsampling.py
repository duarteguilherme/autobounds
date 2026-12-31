"""Reproduce the Hasse guide's monotonicity reversal and run 1,000 draws."""
from itertools import product

import numpy as np
import pandas as pd

from autobounds import DAG, causalProblem


def reversal():
    """Equal instrument arms with treated successes falling from .05 to .04."""
    counts = [50, 25, 20, 5, 45, 20, 31, 4]
    rows = np.repeat(list(product(range(2), repeat=3)), counts, axis=0)
    graph = DAG("Z -> D, D -> Y, U -> D, U -> Y", unob="U")
    problem = causalProblem(graph)
    problem.read_data(raw=pd.DataFrame(rows, columns=list("ZDY")))
    problem.add_assumption(problem.p("D(Z=0)=1&D(Z=1)=0"))
    problem.set_ate("D", "Y")
    return problem


if __name__ == "__main__":
    result = reversal().solve(ci=True, ci_method="kl_subsampling", seed=42)
    print("Full sample", result["full_sample"])
    if result["draws"]:
        print("Repaired draws", result["repaired_draws"])
        print("Unresolved draws", result["unresolved_draws"])

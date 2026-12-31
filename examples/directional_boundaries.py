"""Two reproducible failures of regularity for automatic directional inference."""
from itertools import product
from math import comb, exp
from statistics import NormalDist

import numpy as np
import pandas as pd

from autobounds import DAG, causalProblem


def rare_risk(n, events):
    problem = causalProblem(DAG("D -> Y"))
    raw = pd.DataFrame({"Y": [1] * events + [0] * (n-events)})
    problem.read_data(raw=raw, do="D=1")
    problem.set_estimand(problem.p("Y(D=1)=1"))
    return problem.solve(ci=True, ci_method="directional_delta", seed=42, verbose_result=False)


def monotone_iv(counts):
    problem = causalProblem(DAG("Z -> D, D -> Y, U -> D, U -> Y", unob="U"))
    rows = np.repeat(list(product(range(2), repeat=3)), counts, axis=0)
    problem.read_data(raw=pd.DataFrame(rows, columns=list("ZDY")))
    problem.add_assumption(problem.p("D(Z=0)=1&D(Z=1)=0"))
    problem.set_ate("D", "Y")
    return problem.solve(ci=True, ci_method="directional_delta", seed=42, verbose_result=False)


def main():
    n = 1000
    p = 5/n
    for k in (1, 2):
        result = rare_risk(n, k)
        print(k, "events, simulated upper endpoint", result["97.5% ub bounds"])
        # Ideal Gaussian critical value, independent of Monte Carlo simulation.
        assert (k + NormalDist().inv_cdf(.975) * (k*(1-k/n))**.5) / n < p
    misses = sum(comb(n, k)*p**k*(1-p)**(n-k) for k in (1, 2))
    print("Coverage ceiling from these two counts alone", 1-misses)
    print("Limiting ceiling along p = 5/n", 1-17.5*exp(-5))

    full = monotone_iv([175, 125, 100, 100, 125, 75, 200, 100])
    print("Compatible IV bounds", full["point lb dual"], full["point ub dual"])
    reversal = monotone_iv([175, 125, 95, 105, 125, 75, 205, 95])
    assert not reversal["empirically_compatible"]
    print("Symbolic estimates after reversal", reversal["point lb dual"],
          reversal["point ub dual"])
    # Two independent Binomial(500, .2) counts. Only ties break symmetry.
    tie = sum((comb(500, k)*.2**k*.8**(500-k))**2 for k in range(501))
    print("Probability of violating this one inequality", (1-tie)/2)


if __name__ == "__main__":
    main()

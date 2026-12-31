"""Fuse observational data and randomized factorial arms for P(Y(1,B)=1).

Run python -m examples.factorial_projection with the inference extra installed.
All samples refer to the same population. Assignment is randomized within
the experiment, while natural A, B and all potential outcomes may be dependent.
"""
from itertools import product

import numpy as np
import pandas as pd

from autobounds import DAG, causalProblem


def samples(seed=42):
    rng = np.random.default_rng(seed)
    n = 2000
    u = rng.binomial(1, .5, n)
    a = rng.binomial(1, .2 + .6*u)
    b = rng.binomial(1, .05 + .1*u)

    def risk(a, b, u):
        return .05 + .45*a + .15*b + .25*u

    obs = pd.DataFrame({"A": a, "B": b, "Y": rng.binomial(1, risk(a, b, u))})
    arms = {}
    for a, b in product(range(2), repeat=2):
        latent = rng.binomial(1, .5, 500 + 200*a + 100*b)
        arms[a, b] = pd.DataFrame({"Y": rng.binomial(1, risk(a, b, latent))})
    return obs, arms


def project(obs, arms):
    graph = DAG("A -> Y, B -> Y, U -> A, U -> B, U -> Y", unob="U")
    problem = causalProblem(graph)
    if obs is not None:
        problem.read_data(raw=obs)
    for (a, b), frame in arms.items():
        problem.read_data(raw=frame, do=f"A={a},B={b}")
    problem.set_estimand(problem.p("Y(A=1)=1"))
    return problem.solve(ci=True, ci_method="projection", alpha=.05, verbose_result=False)


if __name__ == "__main__":
    obs, arms = samples()
    print("Population target", .05 + .45 + .15*.1 + .25*.5)
    for label, result in [
        ("Observational", project(obs, {})),
        ("Factorial", project(None, arms)),
        ("Fused", project(obs, arms)),
    ]:
        print(label, result["status"], result["outer"], result["splits"], "splits")

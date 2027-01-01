"""Check empirical delta coverage on draws passing the automatic support screen."""

from itertools import product

import numpy as np
import pandas as pd

from autobounds import DAG, UnsupportedModelError, causalProblem
from autobounds.workflows.stratified import prepare_formula
from autobounds.workflows.stratum_delta import empirical_delta
from examples.gcomp_coverage import DESIGNS


def problem_for(frame, name):
    model = causalProblem(DAG("D -> Y"))
    model.read_data(frame, covariates=["X"])
    if name == "tie":
        model.set_estimand(model.p("Y(D=1)=1&Y(D=0)=0"))
    else:
        model.set_ate("D", "Y")
    return model


def simulate(name, n, reps=1000):
    fraction, propensity, risks = DESIGNS[name]
    lower, upper = (0, .5) if name == "tie" else (.25, .25)
    rng = np.random.default_rng([421, list(DESIGNS).index(name), n])
    template = pd.DataFrame(product(range(2), repeat=3), columns=["X", "D", "Y"])
    options = dict(ci=True, nsamples=2000, verbose_result=False, covariate_target="population")
    formula = prepare_formula(problem_for(template, name), options)
    if formula is None:
        raise RuntimeError("Install the symbolic extra to run the coverage check")
    covered = []
    for _ in range(reps):
        x = rng.binomial(1, fraction, n)
        d = rng.binomial(1, np.array(propensity)[x])
        y = rng.binomial(1, np.array(risks)[x, d])
        frame = pd.DataFrame(dict(X=x, D=d, Y=y))
        options["seed"] = int(rng.integers(2**32))
        try:
            result = empirical_delta(formula, dict(raw=frame, covariates=["X"]), "population", options)
        except UnsupportedModelError:
            # Only incomplete or thin cells should fail in these two models.
            assert np.bincount(4*x + 2*d + y, minlength=8).min() < 5
            continue
        if not covered:
            public = problem_for(frame, name).solve(**options)
            assert result == {key: public[key] for key in result}
        covered.append(result["2.5% lb bounds"] <= lower and result["97.5% ub bounds"] >= upper)
    return dict(design=name, n=n, reps=reps, eligible=len(covered), covered=sum(covered),
                coverage_given_eligible=np.mean(covered))


if __name__ == "__main__":
    rows = [simulate(name, n, 5000 if (name, n) == ("tie", 500) else 1000)
            for name in ("regular", "tie") for n in (100, 500)]
    print(pd.DataFrame(rows).to_csv(index=False), end="")

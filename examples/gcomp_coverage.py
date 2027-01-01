"""Monte Carlo coverage of population bounds under joint logit adjustment."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from multiprocessing import get_context

import numpy as np
import pandas as pd

from autobounds import DAG, causalProblem
from autobounds.workflows.gcomp import FitFailure, GComputation

# P(X=1), treatment probabilities by X, and potential outcome risks by X,D.
BASE = ((.2, .6), (.4, .5))
DESIGNS = {
    "regular": (.5, (.4, .6), BASE),
    "sparse": (.05, (.4, .6), BASE),
    "weak_overlap": (.5, (.05, .95), BASE),
    "tie": (.5, (.4, .6), ((.5, .5), (.5, .5))),
    "near_tie": (.5, (.4, .6), ((.5, .52), (.5, .48))),
}


def model_for(frame, benefit):
    problem = causalProblem(DAG("D -> Y"))
    problem.read_data(frame, adjustment="gcomp", covariates=["X"])
    if benefit:
        problem.set_estimand(problem.p("Y(D=1)=1&Y(D=0)=0"))
    else:
        problem.set_ate("D", "Y")
    return problem


def trial(settings):
    name, n, reps, draws, seed = settings
    fraction, propensity, risks = DESIGNS[name]
    benefit = name in ("tie", "near_tie")
    p0, p1 = np.array(risks).T
    if benefit:
        # Frechet bounds for benefit given the two potential outcome margins.
        conditional = np.array([np.maximum(p1-p0, 0), np.minimum(p1, 1-p0)])
    else:
        conditional = np.array([p1-p0, p1-p0])
    lower, upper = conditional @ [1-fraction, fraction]
    rng = np.random.default_rng([seed, list(DESIGNS).index(name), n])
    # Reuse only the symbolic projection. Each call refits to a fresh sample.
    template = pd.DataFrame(product(range(2), repeat=3), columns=["X", "D", "Y"])
    model = model_for(template, benefit)
    source = next(s["kwargs"] for s in model._operation_log if s["method"] == "read_data")
    options = dict(ci=True, ci_method="auto", nsamples=draws, verbose_result=False)
    plan = GComputation(model, source, options)
    if plan.formula is None:
        raise RuntimeError("Install the symbolic extra to reproduce this study")
    estimates = []
    for _ in range(reps):
        x = rng.binomial(1, fraction, n)
        d = rng.binomial(1, np.array(propensity)[x])
        y = rng.binomial(1, np.array(risks)[x, d])
        frame = pd.DataFrame(dict(X=x, D=d, Y=y))
        options["seed"] = int(rng.integers(2**32))
        try:
            result = plan.evaluate(frame, scores=True)
        except FitFailure:
            continue
        if not estimates:
            # Guard against divergence from the public solve dispatch.
            public = model_for(frame, benefit).solve(**options)
            assert result == {key: public[key] for key in result}
        lo, hi = result["2.5% lb bounds"], result["97.5% ub bounds"]
        assert np.isfinite([lo, hi]).all() and lo <= hi + 1e-10
        estimates.append((lo <= lower and hi >= upper, hi-lo,
                          result["ci method"] == "directional_delta"))
    success = len(estimates)
    coverage, width, directional = (np.mean(estimates, axis=0)
                                    if success else (np.nan,)*3)
    return dict(design=name, target="benefit" if benefit else "ATE", n=n,
                lower=lower, upper=upper, reps=reps, failed=reps-success,
                covered=sum(row[0] for row in estimates), coverage_given_fit=coverage,
                mcse=np.sqrt(coverage*(1-coverage)/success) if success else np.nan,
                mean_width=width, directional_fraction=directional)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=420)
    parser.add_argument("--reps", type=int, default=500)
    parser.add_argument("--draws", type=int, default=2000)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output")
    parser.add_argument("--followup", action="store_true",
                        help="Repeat the regular n=500 and exact tie n=100 cases")
    args = parser.parse_args()
    tasks = [(name, n, args.reps, args.draws, args.seed)
             for name in DESIGNS for n in (100, 500)]
    if args.followup:
        tasks = [task for task in tasks if task[:2] in (("regular", 500), ("tie", 100))]
    with ProcessPoolExecutor(args.workers, mp_context=get_context("spawn")) as pool:
        report = pd.DataFrame(list(pool.map(trial, tasks)))
    if args.output:
        report.to_csv(args.output, index=False, float_format="%.7g")
    print(report.round(4).to_string(index=False))

"""A natural direct effect with a five-level mediator and shared latent cause.

Run python -m examples.five_level_mediation from the repository root.
"""
from argparse import ArgumentParser
from fractions import Fraction
from itertools import product
from time import perf_counter

import pandas as pd

from autobounds import Bounder, DAG


def mediation_data(levels=5):
    """Uniform randomized X, uniform M within X, and risks 1/4 and 3/4."""
    graph = DAG("X -> M, X -> Y, M -> Y, U -> M, U -> Y", unob="U")
    data = pd.DataFrame([
        (x, m, y, Fraction(3 if x == y else 1, 8 * levels))
        for x, m, y in product(range(2), range(levels), range(2))
    ], columns=["X", "M", "Y", "prob"])
    return graph, data


def natural_direct_effect(problem):
    """E[Y(1,M(0)) - Y(0,M(0))] with a binary outcome."""
    terms = [problem.p(f"M(X=0)={m}&Y(X=1,M={m})=1")
             for m in range(problem.number_values["M"])]
    return sum(terms[1:], terms[0]) - problem.p("Y(X=0)=1")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--levels", type=int, default=5)
    parser.add_argument("--compare-full", action="store_true")
    args = parser.parse_args()
    graph, table = mediation_data(args.levels)
    sizes = {"M": args.levels}
    start = perf_counter()
    reduced = Bounder(graph, sizes)
    reduced.load_data(table)
    reduced.set_estimand(natural_direct_effect(reduced))
    program = reduced.write_program()
    print(f"{reduced.response_formulation} program with {len(program.parameters)} variables",
          flush=True)
    bounds = program.run_scip(verbose=False, theta=-1, maxtime=30)
    print(f"Automatic workflow {perf_counter()-start:.3f}s", bounds[:2])
    if not args.compare_full:
        raise SystemExit
    print(graph.complexity(sizes), flush=True)
    start = perf_counter()
    problem = Bounder(graph, sizes, response_formulation="full")
    problem.load_data(table)
    loaded = perf_counter()
    effect = natural_direct_effect(problem)
    parsed = perf_counter()
    problem.set_estimand(effect)
    program = problem.write_program()
    built = perf_counter()
    print(f"Load {loaded-start:.3f}s, query {parsed-loaded:.3f}s, "
          f"program {built-parsed:.3f}s", flush=True)
    bounds = program.run_scip(verbose=False, theta=-1, maxtime=30)
    print(f"Solve {perf_counter()-built:.3f}s", bounds[:2])

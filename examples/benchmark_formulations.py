"""Compare exact-table formulations with a common native SCIP time budget.

Run python -m examples.benchmark_formulations from the checkout. Times include
declaration, compilation, and both native solves, excluding worker startup.
Unfinished endpoints are counted and never treated as matching bounds.
"""
import argparse
from statistics import median
from time import perf_counter

import pandas as pd
from pyscipopt import Model

from autobounds import Bounder, DAG
from autobounds.backends.scip import ScipBackend
from examples.rectangular_identification import adjustment, fixture, front_door, napkin


def cases():
    for design in (adjustment, front_door, napkin):
        graph, table, ref = fixture(design)
        table["prob"] = table["prob"].astype(float)
        yield design.__name__, graph, table, (float(ref), float(ref))
    table = pd.DataFrame({"X": [0, 0, 1, 1], "Y": [0, 1, 0, 1],
                          "prob": [.3, .2, .1, .4]})
    yield "confounded", DAG("X -> Y, U -> X, U -> Y", unob="U"), table, (-.3, .7)
    yield "no_overlap", DAG("X -> Y"), table.assign(prob=[.75, .25, 0, 0]), (-.25, .75)
    yield "projection", DAG("X -> M, M -> Y"), table, (.4, .4)


def measure(graph, data, method, reference, seconds):
    start = perf_counter()
    problem = Bounder(graph)
    problem.load_data(data, formulation=method)
    problem.set_ate("X", "Y")
    model = problem.compile().without_tautologies()
    setup = perf_counter() - start
    solved = 0
    for index, direction in enumerate(("minimize", "maximize")):
        native = ScipBackend.build_model(model, direction)
        native.hideOutput()
        native.setParam("limits/time", seconds)
        native.optimize()
        status = str(native.getStatus())
        if status == "timelimit":
            continue
        if status != "optimal":
            raise RuntimeError(f"{method} {direction} returned {status}")
        for value in (native.getPrimalbound(), native.getDualbound()):
            if abs(value - reference[index]) > 1e-6:
                raise AssertionError((method, direction, value, reference))
        solved += 1
    return problem.last_formulation, setup*1000, (perf_counter()-start)*1000, solved


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--seconds", type=float, default=1.0)
    args = parser.parse_args()
    if args.repeats < 1 or args.seconds <= 0:
        parser.error("Use positive repeats and seconds")
    Model().hideOutput()  # warm up the native library
    print("design requested selected setup_ms total_ms optimal_endpoints")
    for name, graph, data, reference in cases():
        runs = {"joint": [], "auto": []}
        for i in range(args.repeats):
            for method in (list(runs) if i % 2 == 0 else reversed(runs)):
                runs[method].append(measure(graph, data, method, reference, args.seconds))
        for method, results in runs.items():
            selected, setup, total, solved = zip(*results)
            print(name, method, selected[0], round(median(setup), 2),
                  round(median(total), 2), f"{sum(solved)}/{2*args.repeats}", flush=True)


if __name__ == "__main__":
    main()

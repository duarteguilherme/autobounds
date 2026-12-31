"""Compare response strategies on identical queries with native SCIP.

Run python -m examples.benchmark_response_selection from the repository root.
Input generation and worker startup are excluded. Each timing includes both
endpoints and checks their primal and dual bounds against known answers.
"""
import argparse
from statistics import median
from time import perf_counter

from pyscipopt import Model

from autobounds import Bounder, DAG
from autobounds.backends.scip import ScipBackend
from examples.five_level_mediation import mediation_data, natural_direct_effect
from examples.rectangular_identification import adjustment, fixture, front_door, napkin


def designs():
    for design in (adjustment, front_door, napkin):
        graph, table, truth = fixture(design)
        yield design.__name__, graph, {}, table, "ate", (float(truth), float(truth))
    for k in range(2, 6):
        graph, table = mediation_data(k)
        yield f"mediator_{k}", graph, {"M": k}, table, "direct", (-.25, .75)
    graph = DAG("U -> A, U -> B, V -> B, V -> C, X -> A", unob="U,V")
    yield "overlap", graph, {"X": 6}, None, "overlap", (.25, .25)
    for kind in ("sparse", "dense"):
        yield kind, DAG("A -> Y"), {"A": 8}, None, kind, (0, 1)


def measure(mode, graph, sizes, table, query, reference):
    start = perf_counter()
    p = Bounder(graph, sizes, response_formulation=mode)
    if table is not None:
        p.load_data(table)
    if query == "ate":
        p.set_ate("X", "Y")
    elif query == "overlap":
        p.add_assumption(p.p("A(X=5)=1"), "==", .5)
        p.add_assumption(p.p("C=1"), "==", .5)
        p.set_estimand(p.p("A(X=5)=1&C=1"))
    elif query == "direct":
        p.set_estimand(natural_direct_effect(p))
    else:
        levels = 2 if query == "sparse" else sizes["A"]
        p.set_estimand(p.p("&".join(f"Y(A={i})=1" for i in range(levels))))
    model = p.compile()
    built = perf_counter()
    for sense, target in zip(("minimize", "maximize"), reference):
        native = ScipBackend.build_model(model, sense)
        native.hideOutput()
        native.setParam("limits/time", 10)
        native.optimize()
        if native.getStatus() != "optimal":
            raise RuntimeError((query, mode, sense, native.getStatus()))
        for value in (native.getPrimalbound(), native.getDualbound()):
            if abs(value - target) > 1e-6:
                raise AssertionError((query, mode, sense, value, target))
    return (p.response_formulation, len(model.variables),
            (built - start) * 1000, (perf_counter() - start) * 1000)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("Use at least one repetition")
    Model().hideOutput()
    print("design,requested,selected,variables,build_ms,total_ms")
    modes = ["full", "marginal", "auto"]
    for name, *case in designs():
        runs = {mode: [] for mode in modes}
        for i in range(args.repeats):
            start = i % len(modes)
            for mode in modes[start:] + modes[:start]:
                runs[mode].append(measure(mode, *case))
        for mode, entries in runs.items():
            selected, n, setup, total = zip(*entries)
            print(name, mode, selected[0], n[0], round(median(setup), 2),
                  round(median(total), 2), sep=",", flush=True)


if __name__ == "__main__":
    main()

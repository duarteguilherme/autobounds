"""Equivalence, support and identification checks for blockwise data rows."""
from fractions import Fraction
from itertools import combinations, product

import pandas as pd
import pytest

from autobounds import Bounder, DAG, UnsupportedModelError, causalProblem
from examples.rectangular_identification import adjustment, fixture, front_door, napkin


def check_bounds(problem, lower, upper):
    endpoints = problem.write_program().run_scip(verbose=False, theta=-1, maxtime=15)
    for endpoint, target in zip(endpoints[:2], (lower, upper)):
        assert endpoint["primal"] == pytest.approx(float(target), abs=1e-6)
        assert endpoint["dual"] == pytest.approx(float(target), abs=1e-6)


@pytest.mark.parametrize("design, expected", [
    (adjustment, Fraction(1, 5)), (front_door, Fraction(6, 25)),
    (napkin, Fraction(3, 10)),
])
def test_point_id_against_independent_formulas(design, expected):
    dag, data, reference = fixture(design)
    assert reference == expected
    assert dag.is_rectangular(data.columns.drop("prob"))
    problem = Bounder(dag)
    problem.load_data(data.iloc[::-1, ::-1], formulation="rectangular")
    # Inspect the data before adding an objective or graph independences.
    assert all(len(names) == 1 for row in problem.constraints for _, names in row)
    before = len(problem.constraints)
    problem.set_ate("X", "Y")
    assert len(problem.constraints) == before + 1
    reduced = problem.write_program().linearize().model
    assert reduced.objective.degree == 0
    assert reduced.objective.constant == reference
    if design is napkin:
        # Independence between the X and Y types must survive replacement.
        assert not problem.compile().is_linear
    else:
        assert reduced.is_linear
    check_bounds(problem, reference, reference)


@pytest.mark.parametrize("edges, latent", [
    ("X -> M, M -> Y", ""),
    ("X -> M, M -> Y, U -> X, U -> M", "U"),
    ("X -> M, M -> Y, U -> X, U -> Y", "U"),
    ("X -> M, M -> Y, U -> M, U -> Y", "U"),
])
def test_graph_check_matches_explicit_response_rectangles(edges, latent):
    dag = DAG(edges, unob=latent)
    b = Bounder(dag)
    for size in range(1, 4):
        for columns in combinations("XMY", size):
            rectangular = True
            for values in product(range(2), repeat=size):
                event = "&".join(f"{v}={x}" for v, x in zip(columns, values))
                # A cell is rectangular iff its size equals the product of
                # projection sizes. Unused blocks are free in every tuple.
                cell = b.Parser.parse(event)
                counts = [len(set(c)) for c in zip(*cell)]
                volume = 1
                for count in counts:
                    volume *= count
                rectangular &= len(cell) == volume
            assert dag.is_rectangular(columns) == rectangular


def test_partial_report_may_hide_a_parent_in_the_same_district():
    graph = DAG("W -> X, X -> Y, U -> X, U -> Y", unob="U")
    assert graph.is_rectangular(["W", "Y"])
    b = Bounder(graph)
    b.load_data(pd.DataFrame({"W": [0, 0, 1, 1], "Y": [0, 1, 0, 1],
                              "prob": [.45, .05, .2, .3]}), formulation="rectangular")
    b.set_ate("W", "Y")
    check_bounds(b, .5, .5)


def test_no_overlap_does_not_fix_unobserved_risks():
    graph = DAG("X -> Y")
    b = causalProblem(graph)
    data = pd.DataFrame({"X": [0, 0, 1, 1], "Y": [0, 1, 0, 1],
                         "prob": [.75, .25, 0, 0]})
    b.load_data(data, formulation="rectangular")
    b.set_ate("X", "Y")
    check_bounds(b, -.25, .75)


@pytest.mark.parametrize("method", ["joint", "rectangular"])
def test_confounding_stays_partially_identified(method):
    b = Bounder(DAG("X -> Y, U -> X, U -> Y", unob="U"))
    b.load_data(pd.DataFrame({"X": [0, 0, 1, 1], "Y": [0, 1, 0, 1],
                              "prob": [.3, .2, .1, .4]}), formulation=method)
    b.set_ate("X", "Y")
    check_bounds(b, -.3, .7)


def test_incompatible_block_marginals_remain_infeasible():
    # W and Y have independent disturbances and no directed path.
    b = Bounder(DAG("W -> X, Y -> X"))
    b.load_data(pd.DataFrame({"W": [0, 0, 1, 1], "Y": [0, 1, 0, 1],
                              "prob": [.3, .2, .1, .4]}), formulation="rectangular")
    b.set_ate("W", "X")
    assert all(e["end"] == 0 for e in b.write_program().run_scip(verbose=False)[:2])


def test_rectangular_check_precedes_enumeration():
    dag = DAG("A -> Y, B -> Y, C -> Y, D -> Y, E -> Y")
    assert dag.is_rectangular(dag.V)
    assert not dag.is_rectangular(["Y"])
    with pytest.raises(ValueError, match="max_parameters"):
        Bounder(dag, response_formulation="full")
    assert Bounder(dag).response_formulation == "marginal"


def test_rejected_reports_leave_declarations_intact():
    b = Bounder(DAG("X -> Y"))
    data = pd.DataFrame({"Y": [0, 1], "prob": [.25, .75]})
    with pytest.raises(UnsupportedModelError, match="omitted ancestor X"):
        b.load_data(data, formulation="rectangular")
    for kwargs in ({"cond": ["Y"]}, {"do": ["X"]}):
        with pytest.raises(ValueError, match="joint summary"):
            b.load_data(data, formulation="rectangular", **kwargs)
    with pytest.raises(ValueError, match="every joint cell"):
        b.load_data(data.assign(X=1), formulation="rectangular")
    assert b.constraints == []
    b.load_data(data)
    assert b.constraints


def test_multilevel_treatment_and_duplicate_cells():
    b = Bounder(DAG("X -> Y"), {"X": 3})
    data = pd.DataFrame({"X": [0, 0, 0, 1, 1, 2, 2], "Y": [0, 0, 1, 0, 1, 0, 1],
                         "prob": [.1, .1, .1, .1, .2, .3, .1]})
    b.load_data(data, formulation="rectangular")
    b.set_estimand(b.p("Y(X=2)=1") - b.p("Y(X=0)=1"))
    check_bounds(b, Fraction(-1, 12), Fraction(-1, 12))


def test_napkin_with_a_single_common_latent_is_not_point_identified():
    _, data, _ = fixture(napkin)
    graph = DAG("W -> Z, Z -> X, X -> Y, U -> W, U -> X, U -> Y", unob="U")
    problem = Bounder(graph)
    problem.load_data(data, formulation="rectangular")
    problem.set_ate("X", "Y")
    check_bounds(problem, -.085, .515)


@pytest.mark.parametrize("masses", [[-.1, 1.1], [.1, .1], [float("nan"), .5]])
def test_invalid_probabilities_are_not_replayed(masses):
    problem = causalProblem(DAG("X -> Y"))
    with pytest.raises(ValueError):
        problem.load_data(pd.DataFrame({"X": [0, 1], "prob": masses}),
                          formulation="rectangular")
    assert not problem._operation_log
    assert not problem.get_bounder().constraints


def test_all_three_node_binary_projections_against_direct_simulation():
    """Cross all forward arrows and pairwise latent causes in order A,B,C."""
    from collections import Counter, defaultdict
    from math import prod

    counts = Counter()
    for flags in product(range(2), repeat=6):
        graph = DAG()
        for node in "ABC":
            graph.add_v(node)
        for i, (a, b) in enumerate(combinations("ABC", 2)):
            if flags[i]:
                graph.add_e(a, b)
            if flags[i + 3]:
                u = f"U{i}"
                graph.add_v(u)
                graph.add_e(u, a)
                graph.add_e(u, b)
                graph.set_u(u)
        graph.get_top_order()
        # The simulation oracle needs the complete list of response types.
        model = Bounder(graph, response_formulation="full")
        groups = model.Parser.c_parameters
        # Positive test law on the product of district simplexes. This
        # check concerns the data equations alone, before extra restrictions.
        q = {name: Fraction(i+1, len(group)*(len(group)+1)//2)
             for group in groups for i, name in enumerate(group)}
        outcomes = {}
        for state in product(*groups):
            functions = {r[0]: r[1:] for block in state for r in block.split(".")}
            values = {}
            for node in "ABC":
                index = 0
                for parent in sorted(graph.find_parents_no_u(node)):
                    index = 2*index + values[parent]
                values[node] = int(functions[node][index])
            outcomes[state] = values

        positions = {
            (v, key): i
            for v in "ABC"
            for i, key in enumerate(product(range(2), repeat=len(graph.find_parents_no_u(v))))
        }
        for width in (1, 2, 3):
            for columns in combinations("ABC", width):
                cells = defaultdict(list)
                for state, values in outcomes.items():
                    cells[tuple(values[v] for v in columns)].append(state)
                rectangular = all(len(cell) == prod(len(set(c)) for c in zip(*cell))
                                  for cell in cells.values())
                assert graph.is_rectangular(columns) == rectangular
                counts[rectangular] += 1
                data = pd.DataFrame([
                    (*key, sum(prod(q[v] for v in state) for state in cell))
                    for key, cell in cells.items()
                ], columns=[*columns, "prob"])
                problem = Bounder(graph)
                problem.load_data(data)
                if not rectangular:
                    assert problem.last_formulation == "joint"
                    continue
                assert problem.last_formulation == "rectangular"

                def mass(name):
                    if name in q:
                        return q[name]
                    # Evaluate an automatically selected marginal using the
                    # original response distribution, independently of SCIP.
                    event = problem.Parser._decode(name)
                    node = next(iter(event))[0]
                    total = Fraction(0)
                    for block in groups[problem.Parser.owner[node]]:
                        funcs = {v[0]: v[1:] for v in block.split(".")}
                        if all(int(funcs[v][positions[v, key]]) == y
                               for (v, key), y in event.items()):
                            total += q[block]
                    return total

                assert all(mass(name) == value for name, value in problem.unconf_first_nodes)
                strict = Bounder(graph, response_formulation="full")
                strict.load_data(data, formulation="rectangular")
                for row in strict.constraints + problem.constraints:
                    assert sum(c * (1 if name == '1' else mass(name))
                               for c, (name,) in row[:-1]) == 0
    assert counts == {True: 383, False: 65}


def test_marginal_napkin_identifies_effect_with_linked_event_probabilities():
    graph, data, reference = fixture(napkin)
    problem = Bounder(graph, response_formulation="marginal")
    problem.load_data(data)
    problem.set_ate("X", "Y")
    assert problem.response_formulation == "marginal"
    check_bounds(problem, reference, reference)

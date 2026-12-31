"""Check multi-world joins against enumeration and sharp mediation bounds."""
from itertools import product
from random import Random

import pytest

from autobounds import Bounder
from autobounds.Parser import intersect_expr, intersect_tuple_parameters
from examples.five_level_mediation import mediation_data, natural_direct_effect


def test_join_matches_pairwise_oracle_with_missing_districts():
    groups = [["A0", "A1"], ["B0", "B1"], ["C0", "C1"]]
    terms = list(product(*[[""] + group for group in groups]))
    rng = Random(141)
    cases = [(terms, terms[::-2]), (terms[1::2], terms), ([], terms)]
    cases.extend((rng.sample(terms, 4), rng.sample(terms, 6)) for _ in range(100))
    for left, right in cases:
        expected = {intersect_tuple_parameters(a, b) for a in left for b in right}
        expected.discard(False)
        # The first join receives compact terms. Later joins also receive
        # aligned tuples with empty slots from the previous intersection.
        compact = [tuple(name for name in t if name) for t in right]
        result = intersect_expr(left + left, compact, groups)
        assert set(result) == expected
        assert len(result) == len(expected)


def test_five_level_mediator_matches_response_types_and_sharp_bounds():
    graph, data = mediation_data()
    problem = Bounder(graph, {"M": 5}, response_formulation="full")
    problem.load_data(data)
    effect = natural_direct_effect(problem)
    # Parent order for Y is M, X. Directly evaluate all 25,600 types.
    expected = {}
    for m in problem.canModel.iso_params["M"]:
        slot = 2 * int(m[1])
        for y in problem.canModel.iso_params["Y"]:
            contrast = int(y[slot+2]) - int(y[slot+1])
            if contrast:
                expected[m + "." + y] = contrast
    assert len(effect._event) == len(expected)
    assert {name: c for c, (name,) in effect._event} == expected
    problem.set_estimand(effect)
    bounds = problem.write_program().run_scip(verbose=False, theta=-1, maxtime=30)
    # M(1) = M(0)+1 modulo 5 preserves both uniform mediator distributions.
    # Y(1,M(0)) can then be either constant. The control risk is 1/4.
    for endpoint, value in zip(bounds[:2], (-.25, .75)):
        assert endpoint["primal"] == pytest.approx(value, abs=1e-6)
        assert endpoint["dual"] == pytest.approx(value, abs=1e-6)

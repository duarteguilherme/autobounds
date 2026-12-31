"""Verify research reductions against independent calculations and feasible laws."""
from itertools import product

import numpy as np
import pytest

pytest.importorskip('scipy')

from examples.nonlinear_projection import design, parallel_truth, sharp
from examples.projection_reductions import (
    block_extrema, napkin_outer, pooled_parallel, reduced_model,
)


@pytest.mark.parametrize('name', ['frontdoor', 'benefit', 'ties', 'sparse'])
def test_vertex_projection_matches_independent_formulas(name):
    graph, table, p, _ = design(name)
    counts = np.random.default_rng(8000).multinomial(1000, p)
    actual, _ = block_extrema(reduced_model(name, table, graph, counts))
    np.testing.assert_allclose(actual, sharp(name, counts[None], True)[0], atol=1e-7)


def test_parallel_mediators_matches_cubic_scip_optimum():
    graph, table, p, _ = design('parallel')
    graph.order = list(table.columns)
    counts = np.random.default_rng(8000).multinomial(1000, p)
    bounds, size = block_extrema(reduced_model('parallel', table, graph, counts))
    assert size == 100
    np.testing.assert_allclose(bounds, [0, .41682563], atol=1e-6)
    lo, hi = pooled_parallel(graph, counts)
    a, b = parallel_truth()
    assert lo <= a <= b <= hi


def test_napkin_feasibility_constraints_prevent_vertex_reduction():
    graph, table, p, _ = design('napkin')
    counts = np.random.default_rng(8000).multinomial(1000, p)
    with pytest.raises(ValueError, match='Nonlinear feasibility'):
        block_extrema(reduced_model('napkin', table, graph, counts))


def test_napkin_enclosure_includes_random_witnesses_and_support_zeros():
    rng = np.random.default_rng(512)
    types = list(product(range(2), repeat=2))
    for trial in range(40):
        px = rng.multinomial(10, [.25]*4)
        py = rng.multinomial(10, [.25]*4)
        if trial == 0:
            px = [10, 0, 0, 0]
        table = np.zeros((2, 2, 2, 2), dtype=int)
        z1 = rng.integers(0, 11, size=2)
        for i, j in product(range(4), repeat=2):
            w1 = rng.integers(0, 11)
            for w, z in types:
                x = types[i][z]
                y = types[j][x]
                table[w, z, x, y] += (px[i]*py[j]*(w1 if w else 10-w1)
                                      * (z1[w] if z else 10-z1[w]))
        effect = sum(mass*(y[1]-y[0]) for mass, y in zip(py, types))/10
        lo, hi = napkin_outer(table.ravel())
        assert lo-1e-10 <= effect <= hi+1e-10
        coarse = napkin_outer(table.ravel(), bins=1)
        assert coarse[0] <= lo+1e-10 and hi <= coarse[1]+1e-10


def test_objective_free_components_still_require_feasibility():
    from dataclasses import replace
    from autobounds.model import Constraint, Polynomial, Term, Variable

    graph, table, p, _ = design('frontdoor')
    counts = np.random.default_rng(8000).multinomial(1000, p)
    model = reduced_model('frontdoor', table, graph, counts)
    impossible = Constraint(Polynomial((Term(1, ('extra',)), Term(-2))), '==')
    model = replace(model, variables=model.variables+(Variable('extra'),),
                    constraints=model.constraints+(impossible,))
    with pytest.raises(ValueError, match='infeasible'):
        block_extrema(model)

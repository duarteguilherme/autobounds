"""Exact independent-block envelopes and numerical primal/dual checks."""
from itertools import product

import pytest
import sympy as sp

from autobounds import DAG, SymbolicProblem, UnsupportedModelError
from autobounds.backends.scip import ScipBackend


def chain():
    problem = SymbolicProblem(DAG('X -> M, M -> Y'))
    for parent, child in [('X', 'M'), ('M', 'Y')]:
        for level in (0, 1):
            problem.add_data(f'{child}({parent}={level})=1', f'{child}{level}')
    a = problem.p('M(X=0)=0&M(X=1)=1')
    b = problem.p('Y(M=0)=0&Y(M=1)=1')
    problem.set_estimand(a*b)
    return problem, a, b


values = dict(M0=.2, M1=.8, Y0=.3, Y1=.9)


def test_rank_one_frechet_bounds_include_ties_and_zero_cells():
    p, _, _ = chain()
    bounds = p.solve()
    assert p.solver_selection['method'] == 'multilinear'
    assert len(bounds.factors) == 2
    for m0, m1, y0, y1 in product((0, .5, 1), repeat=4):
        point = dict(M0=m0, M1=m1, Y0=y0, Y1=y1)
        expected = (max(0, m1-m0)*max(0, y1-y0), min(1-m0, m1)*min(1-y0, y1))
        assert bounds.evaluate(point) == expected
    sub = {q: sp.Rational(str(values[str(q)])) for q in bounds.symbols}
    assert bounds.lower.subs(sub) == sp.Rational(9, 25)
    assert bounds.upper.subs(sub) == sp.Rational(14, 25)
    with pytest.raises(ValueError, match='incompatible'):
        bounds.evaluate(dict(values, M0=-1))
    with pytest.raises(ValueError, match='Missing'):
        bounds.evaluate({})


def test_nonfactorable_objective_matches_scip_primal_and_dual():
    p, a, b = chain()
    p.set_estimand(a + b - 2*a*b)
    bounds = p.solve()
    assert len(bounds.factors) == 1
    expected = (.38, .48)
    assert bounds.evaluate(values) == pytest.approx(expected)
    model = p.compile().bind(values)
    for sense, endpoint in zip(('minimize', 'maximize'), expected):
        solver = ScipBackend.build_model(model, sense)
        solver.hideOutput()
        solver.optimize()
        assert solver.getStatus() == 'optimal'
        assert solver.getPrimalbound() == pytest.approx(endpoint, abs=1e-6)
        assert solver.getDualbound() == pytest.approx(endpoint, abs=1e-6)


def test_signed_products_respect_local_inequalities_and_exclusions():
    p, a, b = chain()
    p.add_assumption(a, '<=', .7)
    p.add_assumption('Y(M=0)=1&Y(M=1)=0')
    p.set_estimand((2*a - 1)*(-1*b))
    bounds = p.solve()
    assert bounds.evaluate(values) == pytest.approx((-.24, -.12))
    with pytest.raises(ValueError, match='incompatible'):
        bounds.evaluate(dict(values, M0=0))


def test_dependent_data_equations_remain_compatibility_checks():
    p, _, _ = chain()
    p.add_data('M(X=0)=0', 'complement')
    bounds = p.solve()
    assert bounds.evaluate(dict(values, complement=.8)) == pytest.approx((.36, .56))
    with pytest.raises(ValueError, match='incompatible'):
        bounds.evaluate(dict(values, complement=.7))


def test_three_independent_blocks_and_enumeration_limit():
    p, a, b = chain()
    p.add_data('X=1', 'x')
    p.set_estimand(p.p('X=1')*a*b)
    program = p.write_program()
    assert program.solve().evaluate(dict(values, x=.5)) == pytest.approx((.18, .28))
    with pytest.raises(UnsupportedModelError, match='max_candidates'):
        program.solve(max_candidates=2)


@pytest.mark.parametrize('coupled', [False, True])
def test_unsupported_structure_never_pools_independent_components(coupled):
    p, a, b = chain()
    if coupled:
        p.add_assumption(a, '<=', b)
    else:
        p.set_estimand(a*a*b)
    p.write_program()
    assert p.solver_selection['method'] == 'parametric_reduction'


def test_joint_counterfactual_with_unrestricted_simplexes():
    problem = SymbolicProblem(DAG('X -> M, M -> Y'))
    problem.set_estimand('M(X=0)=1&Y(M=0)=1')
    bounds = problem.solve()
    assert bounds.evaluate({}) == (0, 1)
    assert (bounds.lower, bounds.upper) == (0, 1)

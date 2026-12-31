"""Cross-check benchmark reductions against the public inference workflow."""
from itertools import product

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("scipy")
pytest.importorskip("clarabel")

from autobounds import DAG, causalProblem
from examples.ci_paired import kl_risk, factorial
from examples.ci_boundary import estimate, kl, cp
from examples.ci_stress_test import iv_model
from examples.projection_timing import problem_for


@pytest.mark.parametrize("kind,counts", [
    ("trial", [442, 118, 169, 271]),
    ("trial", [498, 502, 0, 0]),
    ("factorial", [232, 18, 161, 89, 105, 145, 71, 179]),
])
def test_profile_matches_joint_likelihood(kind, counts):
    if kind == "trial":
        problem = problem_for(kind,np.array(counts))
    else:
        graph = DAG("A -> B, A -> Y, B -> Y")
        graph.order = list("ABY")
        problem = causalProblem(graph)
        raw = np.repeat(list(product(range(2),repeat=3)),counts,axis=0)
        problem.read_data(raw=pd.DataFrame(raw,columns=list("ABY")))
        def effect(b):
            return problem.p(f"Y(A=1,B={b})=1")-problem.p(f"Y(A=0,B={b})=1")
        problem.set_estimand((effect(0)+effect(1))*.5)
        np.testing.assert_allclose(factorial(np.array(counts))[0], [.434,.434])
    ref=problem.solve(ci=True,ci_method="projection",projection_method="kl",
                      verbose_result=False)
    assert ref["solver"]=="clarabel"
    np.testing.assert_allclose(kl_risk(np.array([counts]),kind)[0][0],ref["outer"],atol=1e-6)


@pytest.mark.parametrize("kind", ["iv", "em"])
def test_repair_matches_compiled_fit(kind):
    counts=np.array([50,25,20,5,45,20,31,4] if kind=="em" else [55,15,15,15,15,50,15,20])
    if kind=="iv":
        problem=problem_for(kind,counts)
    else:
        raw=np.repeat(list(product(range(2),repeat=3)),counts,axis=0)
        problem=iv_model(pd.DataFrame(raw,columns=list("ZDY")),False)
    result=problem.solve(ci=True,ci_method="kl_subsampling",seed=1,nsamples=3,
                         verbose_result=False)
    assert result["full_sample"]["status"]=="repaired"
    fit=estimate(kind,counts[None],True,True)[0][0]
    np.testing.assert_allclose(fit,result["full_sample"]["bounds"],atol=2e-5)


@pytest.mark.parametrize("kind,counts", [
    ("mediation", [80,20]*5+[20,80]*5),
    ("em",[50,25,20,5,45,20,31,4]),
])
def test_small_projection_matches_compiled_constraints(kind,counts):
    if kind=="em":
        raw=np.repeat(list(product(range(2),repeat=3)),counts,axis=0)
        problem=iv_model(pd.DataFrame(raw,columns=list("ZDY")),False)
    else:
        problem=problem_for(kind,np.array(counts))
    for name,fn in [("kl",kl),("cp",cp)]:
        ref=problem.solve(ci=True,ci_method="projection",projection_method=name,verbose_result=False)
        np.testing.assert_allclose(fn(kind,np.array(counts)),ref["outer"],atol=1e-6)


def test_overlap_likelihood_brackets_profile_optimum():
    from scipy.optimize import minimize
    from scipy.special import rel_entr, expit, logit
    from scipy.stats import chi2

    x = np.array([445, 45, 7, 3, 3, 7, 50, 440])
    cells = x.reshape(4, 2)
    successes = np.r_[x[4:].sum(), cells[:, 1]]
    totals = np.r_[x.sum(), cells.sum(1)]
    observed = successes / totals

    def slack(p):
        expected = totals*p
        return chi2.isf(.05, 7)/2 - np.sum(
            rel_entr(successes, expected) + rel_entr(totals-successes, totals-expected))

    def target(p):
        w, a, b, c, d = p
        return (1-w)*(b-a)+w*(d-c)

    outer, inner = kl_risk(x[None], "backdoor")
    for j, sign in enumerate([1, -1]):
        r = minimize(lambda z: sign*target(expit(z)), logit(observed), method="SLSQP",
                     constraints=[dict(type="ineq", fun=lambda z: slack(expit(z)),
                                       jac=lambda z: successes-totals*expit(z))],
                     options={"maxiter": 500, "ftol": 1e-10})
        assert r.success
        assert sign*outer[0, j]-1e-7 <= r.fun <= sign*inner[0, j]+1e-7

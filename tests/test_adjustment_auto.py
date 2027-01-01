"""Estimator selection and empirical affine inference for external covariates."""

from itertools import product
from statistics import NormalDist

import numpy as np
import pandas as pd
import pytest

from autobounds import DAG, UnsupportedModelError, causalProblem


def model(raw, benefit=False, **options):
    problem = causalProblem(DAG("D -> Y"))
    problem.read_data(raw, covariates=["X"], **options)
    if benefit:
        problem.set_estimand(problem.p("Y(D=1)=1&Y(D=0)=0"))
    else:
        problem.set_ate("D", "Y")
    return problem


def frame(tied=False):
    rows = []
    for x, d in product(range(2), repeat=2):
        n = (40 if x == d else 80) * (1 + x)
        risk = .5 if tied else (.75 if x == 0 and d == 1 else .25)
        rows.extend((x, int(i < n * risk), d) for i in range(n))
    return pd.DataFrame(rows, columns=["X", "Y", "D"])


def test_auto_chooses_logit_for_continuous_support_and_reports_reason():
    pytest.importorskip("statsmodels.api")
    pytest.importorskip("cdd.gmp")
    raw = frame()
    raw.X = np.random.default_rng(43).normal(size=len(raw))
    with pytest.warns(UserWarning, match="additive model"):
        problem = model(raw)
    result = problem.solve(ci=True, verbose_result=False)
    assert result["adjustment"] == "gcomp"
    assert "360 covariate combinations" in result["adjustment_reason"]
    assert result["ci method"] == "delta"
    forced = model(raw, adjustment="empirical").solve(strata_solver="symbolic", verbose_result=False)
    assert forced["adjustment"] == "empirical"
    assert forced["strata"]["symbolic"] == len(raw)


def test_many_categorical_combinations_can_share_information():
    rows = pd.DataFrame(product(range(5), range(6), range(2), range(2)),
                        columns=["X", "W", "D", "Y"])
    rows[["X", "W"]] = rows[["X", "W"]].astype("category")
    problem = causalProblem(DAG("D -> Y"))
    with pytest.warns(UserWarning, match="Auto selected regression"):
        problem.read_data(rows, covariates=["X", "W"], adjustment="auto")
    assert problem._operation_log[-1]["kwargs"]["adjustment"] == "gcomp"


def test_saturated_categorical_model_stays_empirical():
    raw = frame()
    raw.X = pd.Categorical(np.arange(len(raw)))
    with pytest.warns(UserWarning, match="saturated"):
        problem = model(raw)
    source = next(s for s in problem._operation_log if s["method"] == "read_data")
    assert source["kwargs"]["adjustment"] == "empirical"


@pytest.mark.parametrize("target", ["fixed", "population"])
def test_empirical_delta_weights_and_root_normalization(target):
    pytest.importorskip("cdd.gmp")
    raw = frame()
    result = model(raw).solve(ci=True, covariate_target=target, verbose_result=False)
    assert result["adjustment"] == "empirical"
    assert result["ci method"] == "delta"
    # Stratum shares 1/3, 2/3. Within-arm Bernoulli variance is 3/16.
    var = (3/16) * ((1/40 + 1/80)/9 + (1/160 + 1/80)*4/9)
    if target == "population":
        var += (1/3)*(2/3)*(.5**2)/len(raw)
    assert result["inference"]["standard_errors"] == pytest.approx([np.sqrt(var)]*2)
    for kind in ("primal", "dual"):
        for side in ("lb", "ub"):
            assert result[f"point {side} {kind}"] == pytest.approx(1/6)
    assert result["2.5% lb bounds"] == pytest.approx(1/6 - NormalDist().inv_cdf(.975)*np.sqrt(var))


def test_tied_empirical_directional_matches_saturated_logit():
    pytest.importorskip("cdd.gmp")
    pytest.importorskip("statsmodels.api")
    raw = frame(tied=True)
    problem = model(raw, benefit=True)
    options = dict(ci=True, seed=77, nsamples=10000, verbose_result=False, covariate_target="population")
    result = problem.solve(**options)
    assert result["ci method"] == "directional_delta"
    assert result["inference"]["near_tie_groups"] == [2, 2]
    assert result == problem.solve(ci_method="directional_delta", **options)
    for kind in ("primal", "dual"):
        assert result[f"point lb {kind}"] == pytest.approx(0)
        assert result[f"point ub {kind}"] == pytest.approx(.5)
    regression = model(raw, benefit=True, adjustment="gcomp").solve(**options)
    for key in ("2.5% lb bounds", "97.5% ub bounds"):
        assert result[key] == pytest.approx(regression[key], abs=.005)
    with pytest.raises(UnsupportedModelError, match="Near ties"):
        problem.solve(ci_method="delta", **options)
    with pytest.raises(ValueError, match="conflict"):
        problem.solve(ci_method="directional_delta", subsample_size=200, **options)


def test_sparse_strata_fall_back_without_fabricating_positive_support():
    pytest.importorskip("cdd.gmp")
    raw = frame()
    raw.loc[(raw.X == 0) & (raw.D == 1), "Y"] = 0
    problem = model(raw)
    with pytest.raises(UnsupportedModelError, match="complete cell"):
        problem.solve(ci=True, ci_method="directional_delta", verbose_result=False)
    result = problem.solve(ci=True, nsamples=4, seed=21, verbose_result=False)
    assert result["ci method"] == "recentered_subsampling"
    assert "complete cell" in result["inference"]["symbolic_fallback"]


def test_empirical_no_root_uses_multinomial_covariance():
    pytest.importorskip("cdd.gmp")
    raw = frame(tied=True)
    problem = causalProblem(DAG("D -> Y, U -> D, U -> Y", unob="U"))
    problem.read_data(raw, covariates=["X"], adjustment="empirical")
    problem.set_ate("D", "Y")
    result = problem.solve(ci=True, verbose_result=False)
    for kind in ("primal", "dual"):
        assert result[f"point lb {kind}"] == pytest.approx(-.5)
        assert result[f"point ub {kind}"] == pytest.approx(.5)
    assert result["inference"]["standard_errors"] == pytest.approx([.5 / np.sqrt(len(raw))]*2)


def test_thin_positive_cells_prefer_subsampling_with_explicit_override():
    pytest.importorskip("cdd.gmp")
    raw = frame().groupby(["X", "D", "Y"]).head(4)
    problem = model(raw)
    auto = problem.solve(ci=True, seed=1, nsamples=5, verbose_result=False)
    assert auto["ci method"] == "recentered_subsampling"
    assert "fewer than five" in auto["inference"]["symbolic_fallback"]
    with pytest.warns(UserWarning, match="Sparse cells"):
        forced = problem.solve(ci=True, ci_method="delta", verbose_result=False)
    assert forced["ci method"] == "delta"

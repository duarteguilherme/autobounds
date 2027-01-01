"""Compare fixed-grid inference with known randomized endpoint formulas."""

import numpy as np
import pandas as pd
import pytest

from autobounds import DAG, UnsupportedModelError, causalProblem


def example(stratified=False, empty=False):
    raw = pd.DataFrame({"D": [0]*100 + [1]*100, "Y": [.1]*75 + [.7]*25 + [.1]*25 + [.7]*75})
    if empty:
        raw.loc[raw.D == 0, "Y"] = .1
    model = causalProblem(DAG("D -> Y"), continuous_outcome="Y", bin_edges=[0, .25, 1])
    if stratified:
        model.read_data(pd.concat([raw.assign(X=x) for x in (0, 1)], ignore_index=True),
                        covariates=["X"])
    else:
        model.read_data(raw)
    model.set_ate("D", "Y")
    return model


@pytest.mark.parametrize("stratified", [False, True])
def test_fixed_grid_directional_matches_randomized_standard_errors(stratified):
    pytest.importorskip("cdd.gmp")
    result = example(stratified).solve(ci=True, seed=44, nsamples=40000, verbose_result=False)
    assert result["ci method"] == "directional_delta"
    assert result["inference"]["target"] == "fixed_grid_outer_bounds"
    assert result["inference"]["paired"]
    assert not result["inference"]["uniform_coverage_guaranteed"]
    for kind in ("primal", "dual"):
        assert result[f"point lb {kind}"] == pytest.approx(-.25)
        assert result[f"point ub {kind}"] == pytest.approx(.75)
    se = np.sqrt((.25**2 + .75**2)*.25*.75 / (200 if stratified else 100))
    assert result["2.5% lb bounds"] == pytest.approx(-.25 - 1.96*se, abs=.003)
    assert result["97.5% ub bounds"] == pytest.approx(.75 + 1.96*se, abs=.003)


@pytest.mark.parametrize("seed", [None, np.random.default_rng(42)])
def test_fixed_grid_subsamples_use_the_same_rows_and_finite_population_correction(seed):
    result = example().solve(ci=True, nsamples=6, subsample_size=100, theta=-1, seed=seed,
                             return_rep_seeds=True, return_subsample_dfs=True, verbose_result=False)
    left, right = (result["weighted_results"][side] for side in ("lower", "upper"))
    assert left["subsample rep seeds"] == right["subsample rep seeds"]
    assert result["subsampling multiplier"] == pytest.approx(1)
    scores = []
    for a, b in zip(left["subsample raw dfs"], right["subsample raw dfs"]):
        pd.testing.assert_frame_equal(a, b)
        control, treated = a.groupby("D").Y.mean()
        scores.append([.25*treated - .25 - .75*control, .25 + .75*treated - .25*control])
    lower, upper = np.array(scores).T
    assert result["2.5% lb bounds"] == pytest.approx(-.5 - np.quantile(lower, .975), abs=1e-5)
    assert result["97.5% ub bounds"] == pytest.approx(1.5 - np.quantile(upper, .025), abs=1e-5)


@pytest.mark.parametrize("empty", [True, False])
def test_both_endpoints_fall_back_together(empty):
    result = example(empty=empty).solve(ci=True, symbolic_timeout=20 if empty else 0,
                                        nsamples=3, seed=42, verbose_result=False)
    assert result["ci method"] == "recentered_subsampling"
    for side in ("lower", "upper"):
        assert result["inference"][side]["symbolic_fallback"]
        assert "alternatives" not in result["inference"][side]


@pytest.mark.parametrize("method", ["projection", "kl_subsampling", "vertex_delta", "directional_delta"])
def test_explicit_method_cannot_silently_change(method):
    with pytest.raises(UnsupportedModelError):
        example().solve(ci=True, ci_method=method, symbolic_timeout=0, verbose_result=False)


def test_fixed_grid_preserves_population_target():
    pytest.importorskip("cdd.gmp")
    result = example(True).solve(ci=True, covariate_target="population", seed=123,
                                 nsamples=100, verbose_result=False)
    assert result["inference"]["covariate_target"] == "population"


def test_fixed_grid_rejects_unavailable_confidence_level():
    with pytest.raises(ValueError, match="95%"):
        example().solve(ci=True, alpha=.1)

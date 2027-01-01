"""Mean differences for discrete outcomes and user-specified category scores."""

from fractions import Fraction

import numpy as np
import pandas as pd
import pytest

from autobounds import Bounder, DAG, SymbolicProblem, causalProblem


def sample():
    return pd.DataFrame([(d, y) for d in (0, 1) for y in range(3)
                         for _ in range(30 if y == 2*d else 10)], columns=["D", "Y"])


def check(result, low, high):
    for kind in ("primal", "dual"):
        assert result[f"point lb {kind}"] == pytest.approx(low, abs=1e-6)
        assert result[f"point ub {kind}"] == pytest.approx(high, abs=1e-6)


@pytest.mark.parametrize("scores,expected", [(None, .8), ([-5, 0, 20], 10),
                                             ([2, 2, 2], 0), ([1, 5, -1], -.8)])
def test_multilevel_ate_is_difference_in_means(scores, expected):
    model = causalProblem(DAG("D -> Y"), number_values={"Y": 3})
    model.read_data(sample())
    model.set_ate("D", "Y", outcome_values=scores)
    check(model.solve(verbose_result=False), expected, expected)


def test_multilevel_ate_with_confounding_has_correct_manski_bounds():
    model = causalProblem(DAG("D -> Y, U -> D, U -> Y", unob="U"), {"Y": 3})
    model.set_ate("D", "Y", outcome_values=np.array([10, 20, 60]))
    model.read_data(sample())
    # Observed contribution is .5 * .4 * (60 - 10). Missing responses
    # contribute between -.5 * (60 - 10) and .5 * (60 - 10).
    check(model.solve(verbose_result=False), -15, 35)


def test_conditional_ate_matches_explicit_expectations():
    model = Bounder(DAG("D -> Y"), {"Y": 3})
    model.set_ate("D", "Y", cond="D=0")
    assert model.estimand == model.E("Y(D=1)", "D=0") - model.E("Y(D=0)", "D=0")


def test_symbolic_mean_preserves_exact_fractional_scores():
    model = SymbolicProblem(DAG("D -> Y"), {"Y": 3})
    expected = (model.p("Y(D=1)=1") - model.p("Y(D=0)=1")) * Fraction(1, 3)
    expected += (model.p("Y(D=1)=2") - model.p("Y(D=0)=2")) * 2
    model.set_estimand(expected)
    expression = model.estimand
    assert model.set_ate("D", "Y", outcome_values=[0, Fraction(1, 3), 2]) is model
    assert model.estimand == expression


@pytest.mark.parametrize("values,error", [
    ([0, 1], ValueError), ([0, 1, np.inf], ValueError), ([0, 1, np.nan], ValueError),
    ([0, 1, "2"], TypeError), ({0, 1, 2}, TypeError), ([True, 1, 2], TypeError),
])
def test_reject_invalid_scores_before_recording_estimand(values, error):
    model = causalProblem(DAG("D -> Y"), {"Y": 3})
    with pytest.raises(error, match="outcome_values"):
        model.set_ate("D", "Y", outcome_values=values)
    assert not model._operation_log


def test_continuous_outcome_rejects_discrete_score_override():
    model = causalProblem(DAG("D -> Y"), continuous_outcome="Y")
    with pytest.raises(ValueError, match="discrete"):
        model.set_ate("D", "Y", outcome_values=[0, 1])


def test_affine_inference_replays_scores_without_clipping():
    pytest.importorskip("cdd.gmp")
    raw = pd.concat([sample().assign(X=i) for i in range(2)])
    model = causalProblem(DAG("D -> Y"), {"Y": 3})
    scores = [0, 10, 100]
    model.set_ate("D", "Y", outcome_values=scores)
    scores[2] = 1
    model.read_data(raw, covariates=["X"])
    result = model.solve(ci=True, ci_method="delta", verbose_result=False)
    check(result, 40, 40)
    assert 1 < result["2.5% lb bounds"] < 40 < result["97.5% ub bounds"]


def test_failed_refits_use_score_span_for_both_tails():
    pytest.importorskip("cdd.gmp")
    pytest.importorskip("statsmodels.api")
    raw = pd.concat([sample().assign(X=i) for i in range(2)])
    model = causalProblem(DAG("D -> Y"), {"Y": 3})
    model.read_data(raw, covariates=["X"], adjustment="gcomp")
    model.set_ate("D", "Y", outcome_values=[-10, 2, 50])
    with pytest.warns(UserWarning, match="failed"):
        result = model.solve(ci=True, nsamples=3, subsample_size=2, seed=41, verbose_result=False)
    check(result, 24, 24)
    assert result["unresolved_draws"] == 3
    assert (result["2.5% lb bounds"], result["97.5% ub bounds"]) == (-60, 60)


def test_kl_subsampling_preserves_effects_above_one():
    pytest.importorskip("scipy")
    model = causalProblem(DAG("D -> Y"), {"Y": 3})
    model.read_data(sample())
    model.set_ate("D", "Y", outcome_values=[0, 10, 100])
    result = model.solve(ci=True, ci_method="kl_subsampling", nsamples=3,
                         seed=55, verbose_result=False)
    assert result["full_sample"]["bounds"] == pytest.approx([40, 40], abs=1e-5)
    assert result["outer"][0] <= 40 <= result["outer"][1]


def test_four_level_score_example_preserves_original_units():
    model = causalProblem(DAG("D -> Y"), {"Y": 4})
    model.set_ate("D", "Y", outcome_values=[0, 10, 50, 100])
    model.read_data(pd.DataFrame({"D": [0, 0, 1, 1], "Y": [0, 1, 2, 3]}))
    check(model.solve(verbose_result=False), 70, 70)

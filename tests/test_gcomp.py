"""Regression standardization and joint uncertainty in probabilities and shares."""

from itertools import product
from statistics import NormalDist

import numpy as np
import pandas as pd
import pytest

from autobounds import DAG, UnsupportedModelError, causalProblem
from autobounds.workflows.gcomp_delta import _gradient


def data():
    # Saturated binary X. Risks differ by 1/2 for x=0 and 0 for x=1.
    rows = []
    for x, d in product(range(2), repeat=2):
        treated = 30 if d and not x else 10
        rows.extend([(x, d, int(i < treated)) for i in range(40)])
    return pd.DataFrame(rows, columns=["X", "D", "Y"])


def setup(raw=None, **options):
    model = causalProblem(DAG("D -> Y"))
    model.read_data(data() if raw is None else raw, adjustment="gcomp",
                    covariates=["X"], **options)
    model.set_ate("D", "Y")
    return model


def check(result, expected):
    for side in ("lb", "ub"):
        for kind in ("primal", "dual"):
            assert result[f"point {side} {kind}"] == pytest.approx(expected, abs=1e-6)


@pytest.mark.parametrize("target,variance", [("population", .8125), ("fixed", .75)])
def test_smooth_sandwich_includes_empirical_composition(target, variance):
    pytest.importorskip("statsmodels.api")
    pytest.importorskip("cdd.gmp")
    raw = data()[["Y", "X", "D"]]
    raw["X"] = raw.X.map({0: "young", 1: "old"})
    result = setup(raw).solve(ci=True, covariate_target=target, verbose_result=False)
    check(result, .25)
    assert result["ci method"] == "delta"
    se = (variance / len(raw)) ** .5
    assert result["inference"]["standard_errors"] == pytest.approx([se]*2)
    assert result["2.5% lb bounds"] == pytest.approx(.25 - NormalDist().inv_cdf(.975)*se)


@pytest.mark.parametrize("roots", [0, 2, 3])
def test_logit_gradient_includes_conditional_denominator(roots):
    rng = np.random.default_rng(12)
    logits = rng.normal(size=5)
    coef = rng.normal(size=(4, 6 + roots))

    def probabilities(eta):
        v = np.exp(np.r_[0, eta])
        return v / v.sum()

    def evaluate(eta):
        p = probabilities(eta)
        if roots:
            joint = p.reshape(roots, -1)
            margin = joint.sum(axis=1)
            p = np.r_[margin, (joint / margin[:, None]).ravel()]
        return coef @ p

    numeric = np.column_stack([(evaluate(logits+h)-evaluate(logits-h))/2e-6
                               for h in np.eye(5)*1e-6])
    np.testing.assert_allclose(_gradient(probabilities(logits), coef, roots), numeric,
                               atol=1e-8)


def test_directional_inference_for_tied_probability_of_benefit():
    pytest.importorskip("statsmodels.api")
    pytest.importorskip("cdd.gmp")
    # Both marginal risks are 1/2. The Frechet lower and upper each tie.
    raw = pd.DataFrame(list(product(range(2), repeat=3))*50, columns=["X", "D", "Y"])
    problem = causalProblem(DAG("D -> Y"))
    problem.read_data(raw, covariates=["X"], adjustment="gcomp")
    problem.set_estimand(problem.p("Y(D=1)=1&Y(D=0)=0"))
    options = dict(ci=True, nsamples=500, seed=8, verbose_result=False)
    result = problem.solve(**options)
    assert result["ci method"] == "directional_delta"
    assert result["inference"]["near_tie_rows"] == [len(raw)]*2
    assert result["point lb dual"] == pytest.approx(0)
    assert result["point ub dual"] == pytest.approx(.5)
    assert result["2.5% lb bounds"] < 0 and result["97.5% ub bounds"] > .5
    assert result == problem.solve(**options)
    with pytest.raises(UnsupportedModelError, match="Near ties"):
        problem.solve(ci_method="delta", **options)


class FrequencyClassifier:
    fits = []

    def fit(self, x, y):
        self.fits.append(len(y))
        self.classes_, counts = np.unique(y, return_counts=True)
        self.classes_ = self.classes_[::-1]
        self.freq = counts[::-1] / len(y)
        return self

    def predict_proba(self, x):
        return np.tile(self.freq, (len(x), 1))


def test_estimator_is_cloned_class_aligned_and_refitted_per_draw():
    pytest.importorskip("cdd.gmp")
    FrequencyClassifier.fits.clear()
    estimator = FrequencyClassifier()
    model = setup(estimator=estimator)
    with pytest.warns(UserWarning, match="root-n"):
        result = model.solve(ci=True, nsamples=4, subsample_size=120, seed=42,
                             verbose_result=False, return_subsample_dfs=True)
    check(result, .25)
    assert FrequencyClassifier.fits == [160] + [120]*4
    assert not hasattr(estimator, "classes_")
    assert result["inference"]["refit"]
    effects = [s[s.D == 1].Y.mean() - s[s.D == 0].Y.mean()
               for s in result["subsample raw dfs"]]
    expected = .25 - np.sqrt(3)*(np.quantile(effects, .975)-.25)
    assert result["2.5% lb bounds"] == pytest.approx(expected)
    with pytest.raises(UnsupportedModelError, match="built-in"):
        model.solve(ci=True, ci_method="delta", verbose_result=False)


def test_sklearn_sequential_predicts_each_history_in_graph_order():
    tree = pytest.importorskip("sklearn.tree")
    models = {v: tree.DecisionTreeClassifier(random_state=0) for v in ("Y", "D")}
    problem = setup(data()[["Y", "X", "D"]], estimator=models, factorization="sequential")
    result = problem.solve(strata_solver="numeric", verbose_result=False)
    check(result, .25)
    assert result["factorization"] == "sequential"
    assert all(not hasattr(model, "tree_") for model in models.values())


def test_builtin_sequential_logit_and_continuous_covariate():
    pytest.importorskip("statsmodels.api")
    pytest.importorskip("cdd.gmp")
    raw = data()
    # Replicate each treatment/outcome combination with symmetric x values.
    raw = pd.concat([raw.assign(X=np.linspace(.1, 2, len(raw))),
                     raw.assign(X=-np.linspace(.1, 2, len(raw)))])
    check(setup(raw, factorization="sequential").solve(verbose_result=False), .25)


def test_incompatible_predictions_are_not_averaged():
    pytest.importorskip("cdd.gmp")
    model = setup(estimator=FrequencyClassifier())
    model.add_assumption(model.p("Y(D=1)=1"), "<=", .1)
    with pytest.raises(ValueError, match="compatibility"):
        model.solve(verbose_result=False)


def test_failed_refits_count_against_both_tails():
    pytest.importorskip("cdd.gmp")
    problem = setup(estimator=FrequencyClassifier())
    with pytest.warns(UserWarning, match="failed"):
        result = problem.solve(ci=True, nsamples=3, subsample_size=2,
                               verbose_result=False, seed=43)
    assert result["unresolved_draws"] == len(result["refit_failures"]) == 3
    assert result["2.5% lb bounds"] == -1 and result["97.5% ub bounds"] == 1


def test_nonlinear_chain_refits_then_solves_numerically():
    rows = [(x, d, m, y) for x, d, m, y in product(range(2), repeat=4)
            for _ in range((3 if d == m else 1)*(3 if m == y else 1)*5)]
    raw = pd.DataFrame(rows, columns=["X", "D", "M", "Y"])
    model = causalProblem(DAG("D -> M, M -> Y"))
    model.read_data(raw, adjustment="gcomp", covariates=["X"],
                    estimator=FrequencyClassifier())
    model.set_ate("D", "Y")
    result = model.solve(verbose_result=False)
    assert result["strata_solver"] == "numeric"
    check(result, .25)


def test_unsupported_inputs_are_explicit():
    with pytest.raises(ValueError, match="adjustment"):
        causalProblem(DAG("D -> Y")).read_data(data(), covariates=["X"],
                                               estimator=FrequencyClassifier())
    with pytest.raises(TypeError, match="predict_proba"):
        setup(estimator=object())
    with pytest.raises(UnsupportedModelError, match="G-computation"):
        setup().solve(ci=True, ci_method="projection")
    with pytest.raises(ValueError, match="Missing response class"):
        setup(data().query("D == 1")).solve(strata_solver="numeric")


def test_sklearn_joint_classifier_keeps_original_estimator_unfitted():
    logistic = pytest.importorskip("sklearn.linear_model").LogisticRegression
    estimator = logistic(C=100000, tol=1e-10, max_iter=500)
    model = setup(estimator=estimator)
    check(model.solve(strata_solver="numeric", verbose_result=False), .25)
    assert not hasattr(estimator, "classes_")


def test_invalid_probability_predictions_fail_closed():
    class Invalid(FrequencyClassifier):
        def predict_proba(self, x):
            return super().predict_proba(x) * .5

    with pytest.raises(ValueError, match="summing to one"):
        setup(estimator=Invalid()).solve(strata_solver="numeric", verbose_result=False)


def test_no_symbolic_search_refits_logit_on_numerical_path():
    pytest.importorskip("statsmodels.api")
    with pytest.warns(UserWarning, match="Each of 2 subsamples") as messages:
        result = setup().solve(ci=True, symbolic_timeout=0, nsamples=2, seed=73,
                               subsample_size=120, verbose_result=False)
    assert len(messages) == 1
    assert result["inference"]["refit"]
    assert result["ci method"] == "recentered_subsampling"
    assert result["strata_solver"] == "numeric"
    assert result["unresolved_draws"] == 0
    check(result, .25)


def test_separation_stops_instead_of_reporting_zero_uncertainty():
    pytest.importorskip("statsmodels.api")
    raw = data()
    raw.X = raw.D
    with pytest.raises(ValueError, match="separation"):
        setup(raw).solve(ci=True, strata_solver="numeric", verbose_result=False)


def test_experimental_pooling_preserves_adjusted_bounds_and_arm_weights():
    pytest.importorskip("statsmodels.api")
    pytest.importorskip("cdd.gmp")
    # Opposite treatment effects and unequal assignment rates and group sizes.
    rows = []
    for x, d in product(range(2), repeat=2):
        n = (80 if d == x else 20) * (1 + x)
        rows.extend((x, d, int(i < n * (.2 if d == x else .8))) for i in range(n))
    problem = causalProblem(DAG("D -> Y"))
    problem.read_data(pd.DataFrame(rows, columns=["X", "D", "Y"]),
                      adjustment="gcomp", covariates=["X"])
    problem.set_estimand(problem.p("Y(D=1)=1&Y(D=0)=0"))
    regular = problem.solve(verbose_result=False)
    assert "experimental_pooling" not in regular
    for option in (True, ["X"]):
        result = problem.solve(experimental_pooling=option, verbose_result=False)
        pooled = result.pop("experimental_pooling")
        assert result == regular
        for kind in ("primal", "dual"):
            assert result[f"point lb {kind}"] == pytest.approx(.2)
            assert result[f"point ub {kind}"] == pytest.approx(.4)
        assert pooled["groups"] == (1 if option is True else 2)
        assert pooled["lower"] == pytest.approx(0 if option is True else .2, abs=1e-8)
        assert pooled["upper"] == pytest.approx(.4)


def test_experimental_pooling_rejects_unsupported_requests():
    with pytest.raises(UnsupportedModelError, match="point estimates"):
        setup().solve(ci=True, experimental_pooling=True)
    with pytest.raises(UnsupportedModelError, match="affine"):
        setup().solve(strata_solver="numeric", experimental_pooling=True)
    with pytest.raises(ValueError, match="baseline"):
        setup().solve(experimental_pooling=["Y"])
    with pytest.raises(ValueError, match="gcomp"):
        causalProblem(DAG("D -> Y")).solve(experimental_pooling=True)

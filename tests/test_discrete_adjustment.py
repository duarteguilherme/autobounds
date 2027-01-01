"""End-to-end checks of empirical standardization with discrete baseline X."""

import pandas as pd
import pytest

from autobounds import DAG, UnsupportedModelError, causalProblem
from examples.discrete_adjustment import benchmark


def check_bounds(result, lower, upper):
    for kind in ("primal", "dual"):
        assert result[f"point lb {kind}"] == pytest.approx(lower, abs=1e-6)
        assert result[f"point ub {kind}"] == pytest.approx(upper, abs=1e-6)


@pytest.mark.parametrize("model", ["identified", "sparse", "iv"])
def test_adjusted_ate_matches_independent_reference(model):
    if model == "iv":
        pytest.importorskip("scipy")
    benchmark(model, 3, seed=121)


def test_adjustment_reverses_pooled_sign_and_skips_unused_categories():
    # Within both strata treatment improves risk by 0.1. Pooled risks
    # are 0.32 treated versus 0.58 untreated because exposure differs.
    rows = []
    for x, d, n, successes in [
        ("a", 0, 10, 1), ("a", 1, 40, 8), ("b", 0, 40, 28), ("b", 1, 10, 8)
    ]:
        rows.extend((x, d, int(i < successes)) for i in range(n))
    data = pd.DataFrame(rows, columns=["X", "D", "Y"])
    data["X"] = pd.Categorical(data.X, categories=["a", "b", "unused"])
    problem = causalProblem(DAG("D -> Y"))
    problem.set_ate("D", "Y")
    problem.read_data(data, covariates=["X"])
    result = problem.solve(verbose_result=False, return_dgps=True)
    check_bounds(result, 0.1, 0.1)
    for endpoint in ("lower", "upper"):
        assert len(result["dgps"][endpoint]["strata"]) == 2


def test_joint_strata_with_no_overlap_and_unequal_shares():
    # The last group has no untreated observations, so its ATE is [0,1].
    rows = [("a", 0, 0, 0), ("a", 0, 1, 1)] * 3
    rows += [("a", 1, 0, 1), ("a", 1, 1, 0), ("b", 1, 1, 1)]
    data = pd.DataFrame(rows, columns=["X", "W", "D", "Y"])
    problem = causalProblem(DAG("D -> Y"))
    problem.read_data(data.sample(frac=1, random_state=4), covariates=["X", "W"])
    problem.set_ate("D", "Y")
    check_bounds(problem.solve(verbose_result=False), 4 / 9, 5 / 9)


def test_subsampling_preserves_target_weights_despite_rounding():
    # A draw of two takes one per group. P(D=1) must stay 0.1, not 0.5.
    x = pd.Categorical(["a"] * 9 + ["b"], categories=["a", "b", "unused"])
    data = pd.DataFrame({"X": x, "D": [0] * 9 + [1], "Y": [0] * 10})
    problem = causalProblem(DAG("D -> Y"))
    problem.read_data(data, covariates=["X"])
    problem.set_estimand(problem.p("D=1"))
    result = problem.solve(ci=True, nsamples=3, seed=42, subsample_size=2,
                           verbose_result=False)
    check_bounds(result, 0.1, 0.1)
    assert result["inference"]["covariate_weights"] == "fixed_full_sample"
    assert result["2.5% lb bounds"] == pytest.approx(0.1, abs=1e-6)
    assert result["97.5% ub bounds"] == pytest.approx(0.1, abs=1e-6)


@pytest.mark.parametrize("conditional", [True, False])
def test_refuse_to_average_ratios(conditional):
    problem = causalProblem(DAG("D -> Y"))
    problem.read_data(pd.DataFrame({"X": [0, 1], "D": [0, 1], "Y": [0, 1]}),
                      covariates=["X"])
    if conditional:
        problem.set_estimand(problem.p("Y=1", cond="D=1"))
    else:
        problem.set_estimand(problem.p("Y(D=1)=1"), div=problem.p("Y(D=0)=1"))
    with pytest.raises(UnsupportedModelError, match="ratio"):
        problem.solve(verbose_result=False)


def test_multiple_stratified_sources_cannot_silently_overwrite_each_other():
    problem = causalProblem(DAG("D -> Y"))
    problem.set_ate("D", "Y")
    for y in (0, 1):
        data = pd.DataFrame({"X": [0, 1], "D": [0, 1], "Y": [y, y]})
        problem.read_data(data, covariates=["X"])
    with pytest.raises(ValueError, match="one stratified"):
        problem.solve(verbose_result=False)


def test_adjusted_subsampling_interval_matches_manual_standardization():
    import numpy as np
    from examples.discrete_adjustment import make_data

    data = make_data("identified", 2)
    problem = causalProblem(DAG("D -> Y"))
    problem.read_data(data, covariates=["X"])
    problem.set_ate("D", "Y")
    result = problem.solve(ci=True, nsamples=5, seed=12, subsample_size=44,
                           return_subsample_dfs=True, verbose_result=False)

    def standardize(frame):
        risks = frame.groupby(["X", "D"]).Y.mean().unstack()
        effects = risks[1] - risks[0]
        return (effects[0] + 2 * effects[1]) / 3

    estimate = standardize(data)
    draws = [standardize(draw) for draw in result["subsample raw dfs"]]
    assert len(set(draws)) > 1
    scale = np.sqrt(44 / (90 - 44))
    low = estimate - scale * (np.quantile(draws, 0.975) - estimate)
    high = estimate - scale * (np.quantile(draws, 0.025) - estimate)
    assert result["2.5% lb bounds"] == pytest.approx(low, abs=1e-6)
    assert result["97.5% ub bounds"] == pytest.approx(high, abs=1e-6)


@pytest.mark.parametrize("model, certified", [("identified", 8), ("sparse", 8), ("iv", 8)])
def test_shared_formula_matches_reference_and_detects_empty_arms(model, certified):
    pytest.importorskip("cdd.gmp")
    if model == "iv":
        pytest.importorskip("scipy")
    result = benchmark(model, 8, solver="symbolic")
    assert result["symbolic"] == certified


def test_formula_checks_every_stratum_for_iv_incompatibility():
    import math
    from examples.discrete_adjustment import make_data

    pytest.importorskip("cdd.gmp")
    data = make_data("iv", 2)
    # D is fixed in group 1 but Y changes with Z, violating exclusion.
    data.loc[data.X == 1, "D"] = 0
    data.loc[data.X == 1, "Y"] = data.loc[data.X == 1, "Z"]
    problem = causalProblem(DAG("Z -> D, D -> Y, U -> D, U -> Y", unob="U"))
    problem.read_data(data, covariates=["X"])
    problem.set_ate("D", "Y")
    result = problem.solve(strata_solver="symbolic", verbose_result=False)
    assert result["strata"] == {"symbolic": 1, "numeric": 1}
    assert math.isnan(result["point lb dual"])
    with pytest.raises(RuntimeError, match="no usable bounds"):
        problem.solve(ci=True, strata_solver="symbolic", nsamples=2, verbose_result=False)


def test_auto_reuses_one_formula_across_threads_and_draws(monkeypatch):
    from autobounds.workflows import stratified
    from examples.discrete_adjustment import make_data

    pytest.importorskip("cdd.gmp")
    original = stratified._timed
    calls = []

    def tracked(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(stratified, "_timed", tracked)
    data = make_data("identified", 8)
    data["region"] = pd.Categorical(data.X // 2)
    data["X"] %= 2
    problem = causalProblem(DAG("D -> Y"))
    problem.read_data(data, covariates=["region", "X"])
    problem.set_ate("D", "Y")
    options = dict(ci=True, nsamples=8, seed=313, subsample_size=500,
                   verbose_result=False, theta=1e-7)
    automatic = problem.solve(ci_workers=2, **options)
    numeric = problem.solve(strata_solver="numeric", **options)
    assert calls == [1]
    assert automatic["strata"]["symbolic"] == 8
    for key in ("point lb dual", "point ub dual", "2.5% lb bounds", "97.5% ub bounds"):
        assert automatic[key] == pytest.approx(numeric[key], abs=1e-6)


def test_symbolic_timeout_uses_one_pair_of_workers_and_cleans_up(monkeypatch):
    from multiprocessing import active_children
    from autobounds.backends import scip_workers
    from examples.discrete_adjustment import make_data, reference

    started = []
    original = scip_workers.EndpointWorker

    def make_worker():
        worker = original()
        started.append(worker.process.pid)
        return worker

    monkeypatch.setattr(scip_workers, "EndpointWorker", make_worker)
    data = make_data("identified", 5)
    problem = causalProblem(DAG("D -> Y"))
    problem.set_ate("D", "Y")
    problem.read_data(data, covariates=["X"])
    result = problem.solve(strata_solver="symbolic", symbolic_timeout=1e-6,
                           verbose_result=False, theta=-1)
    check_bounds(result, *reference(data, "identified"))
    assert len(started) == 2
    assert not set(started).intersection(child.pid for child in active_children())


def test_cancelled_scip_job_does_not_poison_next_solve():
    from autobounds.backends.scip_workers import WorkerGroup

    problem = causalProblem(DAG("D -> Y"))
    problem.set_ate("D", "Y")
    program = problem.write_program()
    with WorkerGroup() as group:
        program.run_scip(verbose=False, maxtime=0)
        cancelled = [worker.process.pid for worker in group.workers.values()]
        assert len(cancelled) == 2
        assert all(not worker.process.is_alive() for worker in group.workers.values())
        result = program.run_scip(verbose=False)
        assert result[0]["dual"] == pytest.approx(-1)
        assert result[1]["dual"] == pytest.approx(1)
        assert all(worker.process.pid not in cancelled for worker in group.workers.values())


def test_missing_arm_patterns_keep_unobserved_responses_free():
    from examples.discrete_adjustment import reference

    pytest.importorskip("cdd.gmp")
    # A three-level treatment produces five distinct support patterns.
    # With only D=2 in a group, neither risk of interest is observed there.
    supports = [(2,), (1,), (0,), (0, 1), (0, 1, 2)]
    rows = [(x, y, d) for x, support in enumerate(supports)
            for d in support for y in (0, 1, int(d == 1))]
    data = pd.DataFrame(rows, columns=["X", "Y", "D"])
    problem = causalProblem(DAG("D -> Y"), number_values={"D": 3})
    problem.read_data(data, covariates=["X"])
    problem.set_ate("D", "Y")
    result = problem.solve(strata_solver="symbolic", symbolic_timeout=10,
                           verbose_result=False)
    assert result["strata"] == {"symbolic": 4, "numeric": 1}
    check_bounds(result, *reference(data, "sparse"))


def test_subsamples_can_lose_either_treatment_arm_without_new_solves(monkeypatch):
    from autobounds.backends.scip_workers import WorkerGroup
    from examples.discrete_adjustment import make_data

    pytest.importorskip("cdd.gmp")
    problem = causalProblem(DAG("D -> Y"))
    problem.read_data(make_data("identified", 3), covariates=["X"])
    problem.set_ate("D", "Y")
    options = dict(nsamples=4, ci=True, seed=30, subsample_size=3,
                   verbose_result=False, theta=1e-7)
    numeric = problem.solve(strata_solver="numeric", **options)

    def unexpected(*args, **kwargs):
        pytest.fail("Binary support patterns should have been projected together")

    monkeypatch.setattr(WorkerGroup, "submit", unexpected)
    symbolic = problem.solve(strata_solver="symbolic", symbolic_timeout=10, **options)
    for key in ("2.5% lb bounds", "97.5% ub bounds"):
        assert symbolic[key] == pytest.approx(numeric[key], abs=1e-6)


def test_integer_certificates_avoid_overflow_in_large_tables():
    import numpy as np
    from autobounds.workflows.stratified import StratumFormula

    # A tiny negative compatibility slack must remain visible even if all
    # normalized floating probabilities round to the same value.
    scale = 10 ** 350
    matrix = [[0, scale, 0], [0, scale, 0], [0, scale, -scale]]
    projection = dict(matrix=matrix, lower=1, upper=1, eq=0, scale=scale)
    n = 10 ** 17
    tables = [np.array([[n, n], [n, n + 1]], dtype=np.int64)]
    endpoints, valid = StratumFormula._evaluate_support(tables, projection)
    assert valid.tolist() == [True, False]
    assert endpoints[0].tolist() == [0.5, 0.5]


def test_nonlinear_chain_waits_for_feasible_primal_values():
    # The conditional treatment-mediator and mediator-outcome contrasts
    # are both 1/2. The chain implies an effect of 1/4 in every group.
    rows = []
    for x in range(2):
        for d in range(2):
            for m in range(2):
                for y in range(2):
                    n = (3 if m == d else 1) * (3 if y == m else 1)
                    rows.extend([(x, d, m, y)] * n * (1 + x))
    data = pd.DataFrame(rows, columns=["X", "D", "M", "Y"])
    problem = causalProblem(DAG("D -> M, M -> Y"))
    problem.set_ate("D", "Y")
    problem.read_data(data, covariates=["X"])
    result = problem.solve(strata_solver="symbolic", verbose_result=False, maxtime=10)
    assert result["strata"] == {"numeric": 2, "symbolic": 0}
    check_bounds(result, 0.25, 0.25)

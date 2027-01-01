"""Paired small-sample benchmark for pooling affine IV bounds before optimization."""

import argparse
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.integrate import quad
from scipy.special import expit

from autobounds import DAG, causalProblem
from autobounds.workflows.gcomp_delta import envelope
from autobounds.workflows.gcomp_models import FitFailure, predict_joint
from autobounds.workflows.stratified import prepare_formula
from examples.discrete_adjustment import iv_reference, make_data


COLUMNS = ("Z", "D", "Y")
DESIGNS = {"tie": (0, 0), "mild": (.25, 0), "strong": (2, .3)}
METHODS = ("pooled", "two", "row")


def compile_iv():
    model = causalProblem(DAG("Z -> D, D -> Y, U -> D, U -> Y", unob="U"))
    model.read_data(make_data("iv", 5), adjustment="gcomp", covariates=["X"])
    model.set_ate("D", "Y")
    formula = prepare_formula(model, dict(strata_solver="symbolic", ci_method="auto",
                                          symbolic_timeout=30, verbose_result=False))
    assert formula and formula.split_root and tuple(formula.columns) == COLUMNS
    return formula


def sample(rng, n, slope, shift):
    x = rng.uniform(-1, 1, n)
    z = rng.integers(2, size=n)
    d = np.where(rng.random(n) < expit(slope * (x - shift)), z, 1 - z)
    y = rng.binomial(1, .4 + .2 * d)
    return pd.DataFrame(dict(X=x, Z=z, D=d, Y=y))


def evaluate(formula, p, x, method):
    """Average within-arm predictions using target X weights, then evaluate."""
    weights = None
    if method != "row":
        arms = p.reshape(-1, 2, 4)
        conditional = arms / arms.sum(axis=2, keepdims=True)
        groups = [conditional]
        if method == "two":
            groups = [conditional[x < 0], conditional[x >= 0]]
            groups = [g for g in groups if len(g)]
        weights = [len(g) for g in groups]
        # Z is randomized with equal allocation. Its margin drops out of the ATE.
        p = np.array([g.mean(axis=0) for g in groups]).reshape(-1, 8) / 2
    (lo, _), (neg_hi, _) = envelope(formula, p)
    return np.average(np.column_stack((lo.max(1), -neg_hi.max(1))),
                      axis=0, weights=weights)


def endpoints(q):
    """Binary IV bounds at q = max(P(D=Z|X), 1-P(D=Z|X))."""
    return np.array([1.2*q - 1, 1 - .8*q])


def verify(formula):
    # Independently check the population formula and symbolic dual against primal LPs.
    tables = {}
    for matches in (1, 3, 5, 6, 9):
        rows = []
        for z in range(2):
            for d in range(2):
                count = matches if d == z else 10 - matches
                for y in range(2):
                    rows.extend([(z, d, y)] * count * (3 if d == y else 2))
        frame = pd.DataFrame(rows, columns=COLUMNS)
        p = frame.value_counts().sort_index().to_numpy()[None, :] / len(rows)
        tables[matches] = p
        expected = iv_reference(frame)
        np.testing.assert_allclose(expected, endpoints(max(matches, 10-matches)/10), atol=1e-9)
        np.testing.assert_allclose(evaluate(formula, p, np.zeros(1), "row"), expected, atol=1e-9)

    # Different Z margins must not reweight the target population within arms.
    x = np.array([-.5, .1, .9])
    joint = np.vstack([tables[i] for i in (1, 3, 9)])
    joint *= np.repeat([[.4, 1.6], [1., 1.], [1.8, .2]], 4, axis=1)
    for method, q in zip(METHODS, (17/30, (.9 + 2*.6)/3, (.9 + .7 + .9)/3)):
        np.testing.assert_allclose(evaluate(formula, joint, x, method), endpoints(q),
                                   atol=1e-9)


def benchmark(formula, name, n, reps, seed):
    slope, shift = DESIGNS[name]
    rng = np.random.default_rng([seed, n, list(DESIGNS).index(name)])
    target = endpoints(quad(lambda x: expit(abs(slope*(x-shift))), -1, 1,
                            points=[shift])[0] / 2)
    fit_ms, paired, fit_ms_paired = [], [], []
    usable = dict.fromkeys(METHODS, 0)
    for i in range(reps):
        frame = sample(rng, n, slope, shift)
        x = frame.X.to_numpy()
        start = perf_counter()
        try:
            p, _ = predict_joint(dict(covariates=["X"], estimator=None, factorization="joint"),
                                 frame, frame, COLUMNS, dict.fromkeys(COLUMNS, 2), COLUMNS)
        except FitFailure:
            continue
        fit_ms.append((perf_counter() - start)*1000)
        results = {}
        for method in METHODS[i % 3:] + METHODS[:i % 3]:
            start = perf_counter()
            try:
                bounds = evaluate(formula, p, x, method)
            except FitFailure:
                continue
            elapsed = (perf_counter() - start)*1000
            usable[method] += 1
            results[method] = [*bounds, elapsed]
        if len(results) == 3:
            values = np.array([results[m] for m in METHODS])
            assert (np.diff(values[:, :2], axis=0) * [1, -1] >= -1e-9).all()
            paired.append(values)
            fit_ms_paired.append(fit_ms[-1])
    for j, method in enumerate(METHODS):
        row = dict(design=name, n=n, method=method, reps=reps, fit_failed=reps-len(fit_ms),
                   incompatible=len(fit_ms)-usable[method], paired=len(paired),
                   true_lower=target[0], true_upper=target[1])
        if paired:
            lo, hi, elapsed = np.array(paired)[:, j].T
            error = abs(np.column_stack((lo, hi))-target).mean(axis=1)
            diff = error - abs(np.array(paired)[:, -1, :2]-target).mean(axis=1)
            row.update(width=(hi-lo).mean(), mae=error.mean(), mae_minus_row=diff.mean(),
                       mcse=diff.std()/np.sqrt(len(diff)), fit_ms=np.median(fit_ms_paired),
                       eval_ms=np.median(elapsed), total_ms=np.median(np.array(fit_ms_paired)+elapsed))
        yield row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reps", type=int, default=500)
    parser.add_argument("--seed", type=int, default=420)
    parser.add_argument("--output")
    args = parser.parse_args()
    start = perf_counter()
    formula = compile_iv()
    print(f"Symbolic setup {perf_counter()-start:.3f} s")
    verify(formula)
    report = pd.DataFrame(row for name in DESIGNS for n in (50, 100, 250, 500, 1000)
                          for row in benchmark(formula, name, n, args.reps, args.seed))
    if args.output:
        report.to_csv(args.output, index=False, float_format="%.7g")
    print(report.round(4).to_string(index=False))

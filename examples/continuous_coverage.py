"""Check coverage of fixed-grid ATE bounds on complete continuous-population designs."""

import argparse
from time import perf_counter

import numpy as np
import pandas as pd

from autobounds import DAG, causalProblem
from autobounds.workflows.continuous_inference import _derive_pair, _spec
from autobounds.workflows.directional import _intervals, _timed
from autobounds.workflows.subsampling import recentered_scale


def design(name, k):
    """Integrate linear densities on [0,1] exactly over the fixed grid."""
    edges = np.arange(k+1) / k
    if name == "iv_tie":
        return "Z -> D, D -> Y, U -> D, U -> Y", np.full((2, 2*k), .25/k), 0.
    tilt = .4
    shift = tilt * (edges**2 - edges)
    mass = np.stack([np.diff(edges - shift), np.diff(edges + shift)]) / 2
    graph = "D -> Y" if name == "randomized" else "D -> Y, U -> D, U -> Y"
    return graph, mass, tilt / 3


def problem(name, counts, k):
    graph = design(name, k)[0]
    iv = name == "iv_tie"
    columns = ["Z", "D", "Y"] if iv else ["D", "Y"]
    grid = np.indices((2, 2, k) if iv else (2, k)).reshape(len(columns), -1).T
    raw = pd.DataFrame(np.repeat(grid, counts.ravel(), axis=0), columns=columns)
    raw["Y"] = (raw.Y + .5)/k
    model = causalProblem(DAG(graph, unob="U" if "U" in graph else ""),
                          continuous_outcome="Y", outcome_range=(0, 1), continuous_bins=k)
    model.read_data(raw)
    model.set_ate("D", "Y")
    return model


def compile_pair(name, counts, k):
    """Derive once for a fixed graph and support. Only cell counts change."""
    model = problem(name, counts, k)
    lo, hi, _ = model._continuous_threshold_weights()
    children = [model._build_continuous_weighted_problem("D", "Y", left, control_scores=right)
                for left, right in ((lo, hi), (hi, lo))]
    result = _timed([_spec(p, {}) for p in children], 20, derive=_derive_pair)
    if "fallback" in result:
        raise RuntimeError(result["fallback"])
    return result["endpoints"]


def bounds(name, counts, k):
    """Independent closed forms for randomized and consistency-only designs."""
    low = np.arange(k)/k
    high = low + 1/k
    arms = counts.sum(axis=-1)
    if name == "randomized":
        if (arms == 0).any():
            raise ValueError("Absent treatment arm")
        p = counts / arms[..., None]
        return np.stack([p[..., 1, :] @ low - p[..., 0, :] @ high,
                         p[..., 1, :] @ high - p[..., 0, :] @ low], axis=-1)
    p = counts / counts.sum(axis=(-1, -2), keepdims=True)
    return np.stack([p[..., 1, :] @ (low-1) - p[..., 0, :] @ high,
                     p[..., 1, :] @ high + p[..., 0, :] @ (1-low)], axis=-1)


def subsample(name, counts, k, draws, rng):
    """Use exact cell-count sampling and analytic solves for the two simple designs."""
    n = int(counts.sum())
    m = int(n**.7)
    point = bounds(name, counts, k)
    sample = rng.multivariate_hypergeometric(counts.ravel(), m, size=draws)
    errors = bounds(name, sample.reshape(draws, 2, k), k) - point
    inward = np.quantile(errors * [1, -1], .975, axis=0)
    return point - inward * [1, -1] * recentered_scale(n, m) / np.sqrt(n)


def study(name, k, n, reps, draws, seed):
    _, mass, effect = design(name, k)
    iv = name == "iv_tie"
    # With a null instrument the two arm tables coincide, so the consistency
    # bounds are attained by always- and never-takers.
    truth = bounds(name, mass.reshape(2, 2, k).sum(axis=0) if iv else mass, k)
    start = perf_counter()
    envelopes = compile_pair(name, np.ones_like(mass, dtype=int), k)
    setup = perf_counter() - start
    rng = np.random.default_rng([seed, k, n, int(iv)])
    public_s = {}
    methods = {"directional_delta": []}
    if not iv:
        methods["recentered_subsampling"] = []
    for _ in range(reps):
        counts = rng.multinomial(n, mass.ravel()).reshape(mass.shape)
        if not counts.all():
            continue
        draw_seed = int(rng.integers(2**32))
        tables = ([counts.ravel().tolist()] if name == "confounded" else
                  [counts.sum(axis=1).tolist(), *counts.tolist()])
        start = perf_counter()
        left, right = [_intervals(dict(env, counts=tables), draws, draw_seed, None)
                       for env in envelopes]
        interval = np.clip([left["2.5% lb bounds"], right["97.5% ub bounds"]], -1, 1)
        elapsed = perf_counter() - start
        if not methods["directional_delta"]:
            model = problem(name, counts, k)
            start = perf_counter()
            public = model.solve(ci=True, ci_method="directional_delta", symbolic_timeout=30,
                                 nsamples=draws, seed=draw_seed, verbose_result=False)
            public_s["directional_delta"] = perf_counter() - start
            if not iv:
                start = perf_counter()
                check = model.solve(ci=True, ci_method="recentered_subsampling", nsamples=draws,
                                    seed=draw_seed, verbose_result=False)
                public_s["recentered_subsampling"] = perf_counter() - start
                np.testing.assert_allclose([check["point lb dual"], check["point ub dual"]],
                                           bounds(name, counts, k), atol=1e-5)
            np.testing.assert_allclose(interval, [public["2.5% lb bounds"], public["97.5% ub bounds"]])
        methods["directional_delta"].append((*interval, elapsed))
        if not iv:
            np.testing.assert_allclose([left["point lb dual"], right["point ub dual"]],
                                       bounds(name, counts, k), atol=1e-8)
            start = perf_counter()
            ci = np.clip(subsample(name, counts, k, draws, np.random.default_rng(draw_seed)), -1, 1)
            methods["recentered_subsampling"].append((*ci, perf_counter()-start))
    for method, results in methods.items():
        low, high, elapsed = np.array(results).T
        covers = (low <= truth[0]) & (high >= truth[1])
        yield dict(design=name, bins=k, n=n, method=method, reps=reps, draws=draws, eligible=len(low),
                   lower=truth[0], upper=truth[1], ate=effect, bounds_coverage=covers.mean(),
                   mcse=np.sqrt(covers.mean()*(1-covers.mean())/len(low)),
                   ate_coverage=((low <= effect) & (high >= effect)).mean(),
                   mean_width=(high-low).mean(), calibration_ms=1000*np.median(elapsed),
                   public_s=public_s[method], public_draws=draws,
                   setup_s=setup if method == "directional_delta" else None)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reps", type=int, default=1000)
    parser.add_argument("--draws", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=714)
    parser.add_argument("--output")
    args = parser.parse_args()
    rows = []
    for case in ("randomized", "confounded", "iv_tie"):
        for bins in ((2,) if case == "iv_tie" else (2, 4, 8)):
            block = list(study(case, bins, 500, args.reps, args.draws, args.seed))
            rows.extend(block)
            print(pd.DataFrame(block).round(4).to_string(index=False), flush=True)
            if args.output:
                pd.DataFrame(rows).to_csv(args.output, index=False, float_format="%.8g")

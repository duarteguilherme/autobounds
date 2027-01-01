"""Check stratified AutoBounds against analytic ATEs and an independent IV LP."""

import argparse
import warnings
from itertools import product
from time import perf_counter

import numpy as np
import pandas as pd

from autobounds import DAG, causalProblem


def make_data(model, strata, seed=42):
    """Generate unequal groups, with exact IV compatibility by construction."""
    rng = np.random.default_rng(seed)
    rows = []
    for x in range(strata):
        size = 30 * (1 + x % 4)
        if model == "iv":
            for d0, d1, y0, y1 in rng.integers(2, size=(size, 4)):
                for z, d in enumerate((d0, d1)):
                    rows.append((x, z, d, (y0, y1)[d]))
        else:
            treated = 0 if model == "sparse" and x % 3 == 0 else size // (2 + x % 3)
            for d, count in enumerate((size - treated, treated)):
                successes = rng.binomial(count, 0.2 + 0.4 * d + 0.1 * (x % 2))
                rows.extend((x, d, int(i < successes)) for i in range(count))
    columns = ["X", "Z", "D", "Y"] if model == "iv" else ["X", "D", "Y"]
    return pd.DataFrame(rows, columns=columns)


def iv_reference(group):
    """Enumerate the 16 binary response types and match both instrument arms."""
    from scipy.optimize import OptimizeWarning, linprog

    types = list(product((0, 1), repeat=4))
    matrix, rhs = [], []
    for z, d, y in product((0, 1), repeat=3):
        matrix.append([int(t[z] == d and t[2 + d] == y) for t in types])
        arm = group[group.Z == z]
        rhs.append(((arm.D == d) & (arm.Y == y)).mean())
    objective = np.array([t[3] - t[2] for t in types])
    bounds = []
    for sign in (1, -1):
        # HiGHS shares a thread pool across calls. Match the projection examples.
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", "Unrecognized options.*threads", OptimizeWarning)
            result = linprog(sign * objective, A_eq=matrix, b_eq=rhs, method="highs",
                             options={"threads": 1})
        if not result.success:
            raise RuntimeError(result.message)
        bounds.append(sign * result.fun)
    return np.array(bounds)


def reference(data, model):
    answer = np.zeros(2)
    for _, group in data.groupby("X", observed=True):
        if model == "iv":
            pair = iv_reference(group)
        else:
            risks = group.groupby("D").Y.mean()
            pair = np.array([risks.get(1, 0) - risks.get(0, 1),
                             risks.get(1, 1) - risks.get(0, 0)])
        answer += len(group) / len(data) * pair
    return answer


def benchmark(model, strata, seed=42, solver="auto", draws=0):
    data = make_data(model, strata, seed)
    expected = reference(data, model)
    start = perf_counter()
    graph = DAG("Z -> D, D -> Y, U -> D, U -> Y", unob="U") if model == "iv" else DAG("D -> Y")
    problem = causalProblem(graph)
    problem.read_data(data, covariates=["X"])
    problem.set_ate("D", "Y")
    result = problem.solve(verbose_result=False, theta=1e-7, strata_solver=solver,
                           ci=bool(draws), ci_method="recentered_subsampling",
                           nsamples=draws, seed=seed)
    elapsed = perf_counter() - start
    actual = np.array([[result[f"point {side} {kind}"] for side in ("lb", "ub")]
                       for kind in ("primal", "dual")])
    np.testing.assert_allclose(actual, np.tile(expected, (2, 1)), atol=1e-6, rtol=0)
    return dict(model=model, strata=strata, n=len(data), seed=seed,
                solver=solver, symbolic=result["strata"]["symbolic"], draws=draws,
                lower=expected[0], upper=expected[1],
                ci_lower=result.get("2.5% lb bounds"), ci_upper=result.get("97.5% ub bounds"),
                max_error=np.max(np.abs(actual - expected)), seconds=elapsed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--strata", nargs="+", type=int, default=[2, 8, 32])
    parser.add_argument("--solver", choices=["auto", "numeric", "symbolic"], default="auto")
    parser.add_argument("--models", nargs="+", default=["identified", "sparse", "iv"],
                        choices=["identified", "sparse", "iv"])
    parser.add_argument("--draws", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default="reports/discrete-adjustment.csv")
    args = parser.parse_args()
    results = []
    for k in args.strata:
        for name in args.models:
            results.append(benchmark(name, k, args.seed, args.solver, args.draws))
            print(results[-1], flush=True)
            pd.DataFrame(results).to_csv(args.output, index=False)

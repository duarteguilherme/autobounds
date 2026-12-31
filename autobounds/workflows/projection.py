"""Confidence regions across observational and experimental samples."""
from math import prod

from ..data_utils import normalize_raw_do
from ..exceptions import UnsupportedModelError
from ..optional import require_optional


def clopper_pearson(successes, totals, splits, alpha=0.05):
    """Bonferroni over all prespecified splits, including unobserved prefixes."""
    import numpy as np

    beta_inv = require_optional("scipy.special", "inference").betaincinv
    tail = alpha / (2 * splits)
    failures = np.subtract(totals, successes)
    lower = np.where(successes == 0, 0., beta_inv(successes, failures + 1, tail))
    upper = np.where(failures == 0, 1., 1 - beta_inv(failures, successes + 1, tail))
    return lower, upper


def add_projection_constraints(problem, raw, alpha=0.05, *, fixed=None, total_splits=None):
    """Bound each split using the history in its own response block.

    Other blocks cancel from the conditional probability on positive paths.
    Cross multiplication leaves the child unrestricted at zero parent mass.
    """
    from collections import Counter
    from ..rectangular import report_plan

    if not 0 < alpha < 1:
        raise ValueError("alpha must be between zero and one")
    if raw is None or raw.empty or not raw.columns.is_unique:
        raise ValueError("Projection requires nonempty raw data with unique columns")
    fixed = fixed or {}
    try:
        plan = report_plan(problem.dag, raw.columns, fixed=fixed)
    except UnsupportedModelError:
        # No block cancellation. Keep the entire prefix in the intervention world.
        plan = [(v, None, tuple(sorted(fixed))) for v in problem.dag.order if v in raw]

    nodes = [node for node, _, _ in plan]
    sizes = problem.number_values
    splits = prod(sizes[v] for v in nodes) - 1
    if splits < 1:
        raise ValueError("A projection sample must have a nonconstant reported variable")
    counts = Counter()
    for row in raw[nodes].itertuples(index=False, name=None):
        key = tuple(int(x) for x in row)
        if any(x != i or not 0 <= i < sizes[v] for x, i, v in zip(row, key, nodes)):
            raise ValueError("Invalid category in projection data")
        for depth in range(len(nodes) + 1):
            counts[key[:depth]] += 1

    def visit(prefix, histories):
        if len(prefix) == len(nodes):
            return
        node, block, inputs = plan[len(prefix)]
        history = {**fixed, **dict(zip(nodes, prefix))}
        world = ','.join(f"{v}={history[v]}" for v in inputs)
        target = f"{node}({world})" if world else node
        old = histories.get(block, ())
        parent = problem.p('&'.join(old)) if old else 1
        for value in range(sizes[node]):
            key = prefix + (value,)
            events = old + (f"{target}={value}",)
            if value < sizes[node] - 1:
                lo, hi = clopper_pearson(
                    counts[key], counts[prefix], total_splits or splits, alpha)
                child = problem.p('&'.join(events))
                if lo > 0:
                    problem.add_assumption(child, ">=", parent * float(lo))
                if hi < 1:
                    problem.add_assumption(child, "<=", parent * float(hi))
            if counts[key]:
                visit(key, {**histories, block: events})

    visit((), {})
    return splits


def _arms(data, sizes):
    """Yield one sample per assignment, conditional on the randomized design."""
    raw = data.get("raw")
    if (raw is None or data.get("summary") is not None or data.get("cond")
            or data.get("covariates") or data.get("inference")
            or not data.get("categorical", True) or data.get("model") is not None):
        raise ValueError("Projection requires unconditional raw discrete observations")
    if not data.get("do"):
        yield {}, raw
        return
    raw, do = normalize_raw_do(raw, data["do"], sizes)
    for _, group in raw.groupby(do, observed=True, sort=True):
        fixed = {v: int(group[v].iloc[0]) for v in do}
        yield fixed, group.drop(columns=do)


def solve_projection(context, *, ci, ci_method, alpha=0.05, maxtime=None,
                     theta=-1, verbose_optimizer=False, verbose_result=True,
                     limits=(None, None), solver="auto", projection_method="cp"):
    """Replay fixed assumptions, replacing sample equalities with a confidence region."""
    if solver not in {"auto", "scip", "clarabel"}:
        raise ValueError("solver must be auto, scip or clarabel")
    if projection_method not in {"cp", "kl"}:
        raise ValueError("projection_method must be cp or kl")
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between zero and one")
    if context._bounders or context.continuous_outcome:
        raise ValueError("Projection requires one discrete problem")
    replay = context._prepare_replay_context()
    problem = replay["prototype"]
    steps = replay["replay_steps"]
    # Count the whole family before installing any inequalities. Even zero-count
    # prefixes within an arm consume their prespecified share of the error budget.
    samples = {}
    splits = 0
    sizes = problem.number_values
    for index, step in enumerate(steps):
        if step["method"] not in {"read_data", "load_data"}:
            continue
        arms = list(_arms(step["kwargs"], sizes))
        for fixed, raw in arms:
            if not (set(raw.columns) | set(fixed)) <= problem.dag.V:
                raise ValueError("Unknown variable in projection data")
            splits += prod(sizes[v] for v in raw.columns) - 1
        samples[index] = arms
    if not splits:
        raise ValueError("Projection requires at least one raw sample with varying categories")

    sources = []
    likelihood = None
    source = 0
    for index, step in enumerate(steps):
        if index not in samples:
            getattr(problem, step["method"])(*step["args"], **step["kwargs"])
            continue
        source += 1
        for fixed, raw in samples[index]:
            count = prod(sizes[v] for v in raw.columns) - 1
            entry = {"source": source, "do": fixed, "n": len(raw), "splits": count}
            if projection_method == "cp":
                add_projection_constraints(problem, raw, alpha, fixed=fixed, total_splits=splits)
                entry["alpha"] = alpha * count / splits
            sources.append(entry)
    if projection_method == "kl":
        from .likelihood import add_likelihood
        arms = (arm for group in samples.values() for arm in group)
        likelihood = add_likelihood(problem, arms, splits, alpha)
    program = problem.write_program()
    if program._missing_estimand:
        from ..Program import MISSING_ESTIMAND
        raise ValueError(MISSING_ESTIMAND)
    model = program.compile(limits).without_tautologies()
    result = _solve(model, likelihood, solver, verbose_optimizer, maxtime, theta)
    result["projection_method"] = projection_method
    result.update({"ci method": ci_method, "alpha": alpha, "splits": splits,
                   "sample size n": sum(arm["n"] for arm in sources), "sources": sources})
    if verbose_result:
        print(f"Projection ({1-alpha:.1%}) {result['status']} {result['outer']}")
    return result


def _solve(model, likelihood, solver, verbose, maxtime, theta):
    from ..backends.conic import solve_conic
    from ..backends.scip import ScipBackend
    from ..results import EndpointResult, SolverResult

    if likelihood and model.eliminated_values.keys() & likelihood.counts.keys():
        # A positive count at a provably impossible cell has infinite KL.
        empty = EndpointResult(end=0)
        return dict(SolverResult(empty, empty, 0., 0.).report(), solver="presolve")
    if solver != "scip":
        from time import monotonic
        start = monotonic()
        result = solve_conic(model, likelihood, verbose=verbose, maxtime=maxtime)
        if result is not None:
            return dict(result, solver="clarabel")
        if solver == "clarabel":
            raise UnsupportedModelError(
                "Clarabel requires an affine program, an installed solver and "
                "two converged endpoints. Use solver='auto' to allow SCIP fallback.")
        if maxtime is not None:
            maxtime = max(0., maxtime - (monotonic()-start))
    result = ScipBackend().solve(model, likelihood=likelihood, verbose=verbose,
                                 maxtime=maxtime, theta=theta)
    return dict(result.report(), solver="scip")

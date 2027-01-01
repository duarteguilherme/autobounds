"""Simultaneous conditional confidence sets and uncertain stratum weights."""

import numpy as np
import pandas as pd

from ..exceptions import UnsupportedModelError
from .projection import _solve, add_projection_constraints, clopper_pearson


def _extreme(values, lower, upper, maximize):
    """Optimize a linear functional on a box intersected with the simplex."""
    order = np.argsort(values)
    weights = lower.copy()
    left = 1.0 - weights.sum()
    for i in order[::-1] if maximize else order:
        take = min(left, upper[i] - weights[i])
        weights[i] += take
        left -= take
        if left <= 0:
            break
    if abs(left) > 1e-9:
        raise RuntimeError("Inconsistent stratum weight limits")
    return float(weights @ values)


def _groups(raw, covariates, target, support):
    def key(row):
        return tuple(None if pd.isna(x) else x for x in row)

    groups = {}
    for _, block in raw.groupby(covariates, observed=True, dropna=False, sort=False):
        label = key(block[col].iloc[0] for col in covariates)
        groups[label] = block.drop(columns=covariates)
    if target == "fixed":
        if support is not None:
            raise ValueError("covariate_support requires covariate_target='population'")
        return groups
    if (not isinstance(support, pd.DataFrame) or set(support.columns) != set(covariates)
            or not support.columns.is_unique or support.empty):
        raise ValueError("Population projection needs covariate_support, a DataFrame "
                         "of all possible covariate combinations specified before sampling.")
    labels = [key(row) for row in support[covariates].itertuples(index=False, name=None)]
    if len(set(labels)) != len(labels) or not groups.keys() <= set(labels):
        raise ValueError("covariate_support must contain each observed combination exactly once")
    return {label: groups.get(label) for label in labels}


def solve_stratum_projection(context, *, ci, ci_method, alpha=0.05, maxtime=None,
                             theta=-1, verbose_optimizer=False, verbose_result=True,
                             limits=(None, None), solver="auto", projection_method="cp",
                             covariate_target="fixed", covariate_support=None):
    """Condition on group counts for within-group inference, then bound shares."""
    if not 0 < alpha < 1 or solver not in ("auto", "clarabel", "scip"):
        raise ValueError("Expected 0 < alpha < 1 and solver auto, clarabel or scip")
    if projection_method != "cp":
        raise UnsupportedModelError("Stratified projection supports Clopper–Pearson only")
    replay = context._prepare_replay_context()
    base = replay["prototype"]
    sources = []
    for step in replay["replay_steps"]:
        if step["method"] in ("read_data", "load_data"):
            sources.append(step["kwargs"])
        else:
            getattr(base, step["method"])(*step["args"], **step["kwargs"])
    if len(sources) != 1 or not sources[0].get("categorical"):
        raise UnsupportedModelError("Use one raw categorical covariate sample for projection")
    if base.estimand is None:
        raise ValueError("Set an estimand before projection")
    raw, covariates = sources[0]["raw"], sources[0]["covariates"]
    if raw.empty or not set(raw.columns).difference(covariates) <= base.dag.V:
        raise ValueError("Expected nonempty projection data with observed graph variables")
    groups = _groups(raw, covariates, covariate_target, covariate_support)
    counts = np.array([0 if block is None else len(block) for block in groups.values()])
    uncertain = covariate_target == "population" and len(groups) > 1
    weight_alpha = alpha / 2 if uncertain else 0.
    if uncertain:
        lower, upper = clopper_pearson(counts, len(raw), len(groups), weight_alpha)
    else:
        lower = upper = counts / len(raw)
    # Conditional on the entire covariate sample, only populated groups
    # need sampling constraints. Unseen levels retain the full causal model.
    per_group = (alpha - weight_alpha) / np.count_nonzero(counts)
    records, intervals = [], []
    for i, (label, block) in enumerate(groups.items()):
        problem = base._copy_for_replay()
        if block is not None:
            add_projection_constraints(problem, block, per_group)
        model = problem.write_program().compile(limits).without_tautologies()
        result = _solve(model, None, solver, verbose_optimizer, maxtime, theta)
        records.append(dict(covariates=dict(zip(covariates, label)), n=int(counts[i]),
                            weight_limits=[float(lower[i]), float(upper[i])],
                            alpha=per_group if block is not None else 0.,
                            solver=result["solver"], status=result["status"],
                            outer=result["outer"]))
        intervals.append(result["outer"])

    status = "converged"
    outer = None
    if any(record["status"] == "infeasible" for record in records):
        status = "infeasible"
    elif any(interval is None for interval in intervals):
        status = "unfinished"
    else:
        if any(record["status"] != "converged" for record in records):
            status = "unfinished"
        bounds = np.asarray(intervals)
        outer = [_extreme(bounds[:, i], lower, upper, bool(i)) for i in range(2)]
    if verbose_result:
        print(f"Stratified projection ({1-alpha:.1%}) {status} {outer}")
    return {"ci method": ci_method, "projection_method": "cp", "alpha": alpha,
            "covariate_target": covariate_target, "weight_alpha": weight_alpha,
            "sample size n": len(raw), "sources": records, "status": status,
            "outer": outer}

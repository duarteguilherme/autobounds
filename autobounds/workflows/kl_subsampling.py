"""KL-repaired subsampling for one discrete multinomial sample."""
from collections import Counter
from dataclasses import replace
from fractions import Fraction
from itertools import product
from math import ceil, inf, isfinite, log, prod, sqrt

import numpy as np

from ..Q import Query
from ..backends.conic import fit_conic, solve_conic
from ..backends.scip import ScipBackend
from ..exceptions import UnsupportedModelError
from ..optional import require_optional
from ..rectangular import report_plan
from .likelihood import LikelihoodRegion
from .projection import _arms


def guo_richardson_cutoff(n, k, alpha):
    """Invert the Chernoff bound using Guo and Richardson (2020), Thm. 1.

    G(t) has coefficient ratio (1-(j-1)/n)*(j+k-2)/j at degree j.
    Any t in (0,1] gives a valid upper cutoff for n KL, including t=1.
    """
    optimize = require_optional("scipy.optimize", "inference")
    special = require_optional("scipy.special", "inference")
    j = np.arange(1, n+1, dtype=float)
    coeff = np.r_[0., np.cumsum(np.log1p(-(j-1)/n) + np.log1p((k-2)/j))]
    powers = np.arange(n+1)

    def bound(t):
        return (special.logsumexp(coeff + powers*log(t)) - log(alpha))/t

    return float(min(bound(1.), optimize.minimize_scalar(
        bound, bounds=(0., 1.), method="bounded").fun))


def _compile(context, limits):
    """Compile once, with a variable for each distinct reported block mass.

    On a positive path, the mass for a block equals the product of the
    conditional splits belonging to that block. For nonrectangular reports
    use one polynomial for the whole cell and leave it to SCIP.
    """
    if context._bounders or context.continuous_outcome:
        raise ValueError("KL subsampling requires one discrete problem")
    replay = context._prepare_replay_context()
    problem = replay["prototype"]
    samples = []
    for step in replay["replay_steps"]:
        if step["method"] in {"read_data", "load_data"}:
            samples.extend(_arms(step["kwargs"], problem.number_values))
        else:
            getattr(problem, step["method"])(*step["args"], **step["kwargs"])
    if len(samples) != 1:
        raise ValueError("KL subsampling requires one raw sample or one fixed arm")
    fixed, raw = samples[0]
    if raw.empty or not raw.columns.is_unique or len(raw) < 2:
        raise ValueError("Provide at least two rows with unique column names")
    try:
        plan = report_plan(problem.dag, raw.columns, fixed=fixed)
    except UnsupportedModelError:
        plan = [(v, None, tuple(fixed)) for v in raw]
    nodes = [v for v, _, _ in plan]
    sizes = [problem.number_values[v] for v in nodes]
    if prod(sizes) < 2:
        raise ValueError("At least two possible cells are required")
    for v, size in zip(nodes, sizes):
        if not raw[v].isin(range(size)).all():
            raise ValueError("Invalid category in projection data")
    frequencies = Counter(raw[nodes].itertuples(index=False, name=None))
    cells = list(product(*(range(size) for size in sizes)))
    reserved = {name for _, name in problem.parameters}
    names = {}
    paths = []
    for cell in cells:
        values = {**fixed, **dict(zip(nodes, cell))}
        blocks = {}
        for depth, (node, block, inputs) in enumerate(plan):
            world = ','.join(f"{v}={values[v]}" for v in inputs)
            target = f"{node}({world})" if world else node
            events, depths = blocks.setdefault(block, ([], []))
            events.append(f"{target}={cell[depth]}")
            depths.append(depth)
        path = []
        for events, depths in blocks.values():
            key = '&'.join(events)
            if key not in names:
                name = f"_ab_fit_{len(names)}"
                while name in reserved:
                    name += "_"
                names[key] = name
                problem.add_parameter(name)
                problem.add_assumption(Query([(1, [name])]), "==", problem.p(key))
            path.append((names[key], depths))
        paths.append(path)
    program = problem.write_program()
    if program._missing_estimand:
        from ..Program import MISSING_ESTIMAND
        raise ValueError(MISSING_ESTIMAND)
    model = program.compile(limits).without_tautologies()
    return model, cells, paths, np.array([frequencies[c] for c in cells]), nodes


def _empirical(cells, paths, counts):
    """Pin only masses identified on positive paths, preserving zero support."""
    prefix = Counter()
    for cell, count in zip(cells, counts):
        for depth in range(len(cell)+1):
            prefix[cell[:depth]] += int(count)
    fixed = {}
    for cell, path, count in zip(cells, paths, counts):
        if not count:
            continue
        ratios = [prefix[cell[:d+1]]/prefix[cell[:d]] for d in range(len(cell))]
        for name, depths in path:
            mass = prod(ratios[d] for d in depths)
            if abs(fixed.setdefault(name, mass) - mass) > 1e-12:
                return None
    return fixed


def _scip(model, sense, maxtime, likelihood=None):
    """Run one in-process optimization, retaining both sides of the gap."""
    from pyscipopt import quicksum, log as scip_log

    solver = ScipBackend.build_model(model, sense)
    try:
        solver.hideOutput()
        solver.setRealParam("limits/absgap", 1e-7)
        solver.setRealParam("numerics/feastol", 1e-9)
        if maxtime is not None:
            solver.setRealParam("limits/time", float(maxtime))
        if likelihood is not None:
            variables = {v.name: v for v in solver.getVars()}
            loss = solver.addVar(lb=0.)
            solver.addCons(loss >= quicksum(-w*scip_log(variables[name])
                                            for name, w in likelihood.counts.items()))
            solver.setObjective(loss, 'minimize')
        solver.optimize()
        if solver.getStatus() == 'infeasible':
            return 'infeasible'
        if not solver.getNSols():
            return None
        dual = solver.getDualbound()
        if likelihood is not None:
            return {name: solver.getVal(v) for name, v in variables.items()}, dual
        if abs(dual - solver.getPrimalbound()) > 1e-6:
            return None
        return dual
    finally:
        solver.freeProb()


def _bounds(model, fixed, solver, maxtime, *, fitted=False):
    if fixed is None or fixed.keys() & model.eliminated_values.keys():
        return None
    # Allow tiny residuals in the fitted primal witness, never in empirical data.
    tol = 1e-9 if fitted else 0.
    variables = tuple(replace(v, lower=max(0., fixed[v.name]-tol),
                              upper=min(1., fixed[v.name]+tol))
                      if v.name in fixed else v for v in model.variables)
    pinned = replace(model, variables=variables)
    if solver != "scip":
        report = solve_conic(pinned, maxtime=maxtime)
        if report is not None:
            return report["outer"]
        if not fitted or solver == "clarabel":
            return None
    bounds = []
    for sense in ("minimize", "maximize"):
        value = _scip(pinned, sense, maxtime)
        if value is None or value == "infeasible" or not isfinite(value):
            return None
        bounds.append(value)
    return bounds if bounds[0] <= bounds[1]+1e-7 else None


def _estimate(model, cells, paths, counts, solver, maxtime, tolerance, cutoff=inf):
    """Fit the law, then optimize over all latent completions of that law."""
    fixed = _empirical(cells, paths, counts)
    bounds = _bounds(model, fixed, solver, maxtime)
    if bounds is not None:
        return dict(status="compatible", bounds=bounds, loss=0., gap=0.)
    weights = Counter()
    n = int(counts.sum())
    entropy = 0.
    for path, count in zip(paths, counts):
        if count:
            entropy -= count*log(count/n)
            for name, _ in path:
                weights[name] += int(count)
    if weights.keys() & model.eliminated_values.keys():
        return dict(status="rejected", reason="impossible observed cell")
    likelihood = LikelihoodRegion(dict(weights), 0., n)
    fit = fit_conic(model, likelihood, maxtime) if solver != "scip" else None
    if fit is None and solver != "clarabel":
        fit = _scip(model, "minimize", maxtime, likelihood)
    if fit == "infeasible":
        return dict(status="rejected", reason="no compatible fit")
    if fit is None:
        return dict(status="unresolved")
    values, dual = fit
    if not isfinite(dual) or any(not isfinite(x) for x in values.values()):
        return dict(status="unresolved")
    values = {name: min(1., max(0., x)) for name, x in values.items()}
    if any(values[name] <= 0 for name in weights):
        return dict(status="unresolved")
    loss = -sum(w*log(values[name]) for name, w in weights.items())
    gap = abs(loss-dual)
    score = max(0., loss-entropy)
    info = dict(loss=float(score), gap=float(gap))
    if gap > tolerance or loss < entropy-tolerance:
        return dict(status="unresolved", **info)
    if dual-entropy > cutoff:
        return dict(status="rejected", **info)
    if score > cutoff:
        return dict(status="unresolved", **info)
    # Preserve all positive fitted cells, even ones with zero empirical count.
    # Different latent completions can share this fitted observable law.
    fitted = {}
    law = []
    for path, count in zip(paths, counts):
        mass = prod(values.get(name, 0.) for name, _ in path)
        law.append(mass)
        if count or mass > 1e-9:
            fitted.update((name, values[name]) for name, _ in path)
    if abs(sum(law)-1) > 1e-6:
        return dict(status="unresolved", **info)
    bounds = _bounds(model, fitted, solver, maxtime, fitted=True)
    if bounds is None:
        return dict(status="unresolved", **info)
    return dict(status="repaired", bounds=bounds, law=law, **info)


def _interval(bounds, errors, alpha, multiplier, limits):
    """Use an order statistic, counting unresolved draws at positive infinity."""
    rank = ceil((1-Fraction(str(alpha)))*len(errors))
    cutoff = max(0., sorted(errors)[rank-1])
    a, b = limits
    if not isfinite(cutoff):
        return None, [a, b] if a is not None and b is not None else None
    lo, hi = bounds[0]-multiplier*cutoff, bounds[1]+multiplier*cutoff
    return float(cutoff), [max(lo, a) if a is not None else lo,
                           min(hi, b) if b is not None else hi]


def solve_kl_subsampling(context, *, ci, ci_method, nsamples=1000, alpha=.05,
                         subsample_size=None, seed=None, rep_seeds=None,
                         limits=(None, None), solver="auto", maxtime=None,
                         repair_tolerance=1e-5, verbose_result=True):
    """Screen once and use the same minimum-KL estimator at both sample sizes."""
    if solver not in {"auto", "clarabel", "scip"}:
        raise ValueError("solver must be auto, clarabel or scip")
    if not 0 < alpha < 1 or not isfinite(repair_tolerance) or repair_tolerance <= 0:
        raise ValueError("Expected 0 < alpha < 1 and positive finite repair_tolerance")
    if not isinstance(nsamples, (int, np.integer)) or nsamples < 1:
        raise ValueError("nsamples must be a positive integer")
    if rep_seeds is not None and (seed is not None or len(rep_seeds) != nsamples):
        raise ValueError("Supply either seed or one rep_seed per draw")
    if maxtime is not None and (maxtime < 0 or not isfinite(maxtime)):
        raise ValueError("maxtime must be finite and nonnegative")
    if not any(s["method"] == "set_estimand" for s in context._operation_log) and any(
            s["method"] == "set_ate" for s in context._operation_log):
        limits = (max(-1., limits[0]) if limits[0] is not None else -1.,
                  min(1., limits[1]) if limits[1] is not None else 1.)
    model, cells, paths, counts, nodes = _compile(context, limits)
    n = int(counts.sum())
    if subsample_size is None:
        # Round down exactly even at perfect cubes, e.g. n=1000.
        m = int(n**(2/3))
        if (m+1)**3 <= n*n:
            m += 1
    else:
        m = subsample_size
    if not isinstance(m, (int, np.integer)) or not 0 < m < n:
        raise ValueError("subsample_size must be an integer strictly between 0 and n")
    conic = model.is_linear and solver != "scip"
    if conic:
        try:
            require_optional("clarabel", "inference")
        except ImportError:
            if solver == "clarabel":
                raise
            conic = False
    if solver == "clarabel" and not conic:
        raise UnsupportedModelError("Clarabel requires an affine response program")
    if not conic:
        solver = "scip"
    screen = guo_richardson_cutoff(n, len(cells), alpha)
    multiplier = sqrt(m/(n-m))
    result = {"ci method": ci_method, "alpha": alpha, "sample size n": n,
              "subsample size b": int(m), "subsampling multiplier": multiplier,
              "screen_cutoff": screen, "outer": None, "columns": nodes,
              "nsamples": int(nsamples), "draws": 0}

    def estimate(sample, cutoff=inf):
        return _estimate(model, cells, paths, sample, solver, maxtime,
                         repair_tolerance, cutoff)

    full = estimate(counts, screen)
    result["full_sample"] = full
    if "bounds" not in full:
        result["status"] = full["status"]
        if verbose_result:
            print(f"KL subsampling {result['status']} on the full sample")
        return result
    if "law" not in full:
        full["law"] = (counts/n).tolist()
    lo, hi = full["bounds"]
    rng = np.random.default_rng(seed)
    errors = []
    repairs = unresolved = 0
    for i in range(nsamples):
        if rep_seeds is not None:
            rng = np.random.default_rng(rep_seeds[i])
        # Sampling cell counts is identical in law to drawing rows without replacement.
        draw = estimate(rng.multivariate_hypergeometric(counts, m))
        if "bounds" not in draw:
            errors.append(inf)
            unresolved += 1
        else:
            repairs += draw["status"] == "repaired"
            left, right = draw["bounds"]
            errors.append(max(left-lo, hi-right))
    cutoff, outer = _interval(full["bounds"], errors, alpha, multiplier, limits)
    result.update(status="converged" if cutoff is not None else
                  ("full_range" if outer is not None else "unresolved"),
                  draws=int(nsamples), repaired_draws=repairs, unresolved_draws=unresolved,
                  joint_cutoff=cutoff, outer=outer)
    if verbose_result:
        print(f"KL subsampling ({1-alpha:.1%}) {result['status']} {outer}")
    return result

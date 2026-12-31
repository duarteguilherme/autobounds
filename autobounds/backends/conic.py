"""Sparse affine and log-likelihood projection programs for Clarabel."""
from math import isfinite
from time import monotonic

from ..results import EndpointResult, SolverResult


def solve_conic(model, likelihood=None, *, verbose=False, maxtime=None):
    """Return a projection report, or None if a reliable solve is unavailable.

    Each likelihood key is a nonnegative probability variable tied to its
    response expression by an ordinary model equality. Thus is_linear checks
    the objective, every user assumption and every likelihood factor.
    """
    if model.parameters or not model.is_linear or not model.variables:
        return None
    try:
        import clarabel as cb
    except ModuleNotFoundError as exc:
        if exc.name == "clarabel":
            return None
        raise
    import numpy as np

    zero, objective, matrix, rhs, cones, offset = _matrices(cb, model, likelihood)
    settings = cb.DefaultSettings()
    settings.verbose = verbose
    settings.max_threads = 1
    endpoints = []
    start = monotonic()
    for sign in (1, -1):
        for scale in (1., 10.):
            if maxtime is not None:
                settings.time_limit = max(0., maxtime - (monotonic()-start))
            solver = cb.DefaultSolver(zero, sign*scale*objective, matrix,
                                      np.asarray(rhs), cones, settings)
            result = solver.solve()
            if result.status not in (cb.SolverStatus.AlmostSolved,
                                     cb.SolverStatus.InsufficientProgress):
                break
        # Ask SCIP to confirm infeasibility or resolve ambiguous numerical exits.
        if result.status != cb.SolverStatus.Solved:
            return None
        primal = offset + sign*result.obj_val/scale
        dual = offset + sign*result.obj_val_dual/scale
        if not all(map(isfinite, (primal, dual))):
            return None
        endpoints.append(EndpointResult(primal, dual, result.solve_time, 1))
    lower, upper = endpoints
    width = upper.dual - lower.dual
    gap = width - (upper.primal - lower.primal)
    report = SolverResult(lower, upper, width, gap/max(abs(width), 1e-15)).report()
    return report if report["status"] == "converged" else None


def _matrices(cb, model, likelihood, *, fit=False):
    """Construct a projection, or minimize negative log likelihood for repair."""
    import numpy as np
    from scipy import sparse

    weights = {}
    if likelihood is not None:
        weights = {name: count / likelihood.sample_size
                   for name, count in likelihood.counts.items()}
        budget = likelihood.budget / likelihood.sample_size
    index = {v.name: i for i, v in enumerate(model.variables)}
    n = len(index)
    size = n + len(weights)
    rows, cols, values, rhs = [], [], [], []

    def append(entries, bound):
        for column, value in entries:
            rows.append(len(rhs))
            cols.append(column)
            values.append(float(value))
        rhs.append(float(bound))

    def coefficients(poly, sign=1):
        return ((index[t.variables[0]], sign*t.coefficient)
                for t in poly.terms if t.variables)

    for equality in (True, False):
        for constraint in model.constraints:
            if (constraint.relation == "==") != equality:
                continue
            poly = constraint.expression
            sign = -1 if constraint.relation == ">=" else 1
            append(coefficients(poly, sign), -sign*poly.constant)
        if equality:
            equalities = len(rhs)
    for i, var in enumerate(model.variables):
        if var.lower is not None:
            append([(i, -1)], -var.lower)
        if var.upper is not None:
            append([(i, 1)], var.upper)
    if weights and not fit:
        append(((i, -w) for i, w in enumerate(weights.values(), n)), budget)
    cones = [cb.ZeroConeT(equalities), cb.NonnegativeConeT(len(rhs)-equalities)]
    # Ax + s = b with s = (t, 1, mass) implies exp(t) <= mass.
    for i, name in enumerate(weights, n):
        append([(i, -1)], 0)
        append([], 1)
        append([(index[name], -1)], 0)
        cones.append(cb.ExponentialConeT())

    matrix = sparse.csc_matrix((values, (rows, cols)), shape=(len(rhs), size))
    zero = sparse.csc_matrix((size, size))
    objective = np.zeros(size)
    for i, value in coefficients(model.objective):
        objective[i] = float(value)
    offset = float(model.objective.constant)
    if fit:
        objective[:n] = 0.
        objective[n:] = [-weight for weight in weights.values()]
        offset = 0.
    return zero, objective, matrix, np.asarray(rhs), cones, offset


def fit_conic(model, likelihood, maxtime=None):
    """Return a fitted primal vector and a lower bound on total log loss."""
    import clarabel as cb

    zero, c, matrix, rhs, cones, _ = _matrices(cb, model, likelihood, fit=True)
    settings = cb.DefaultSettings()
    settings.max_threads = 1
    settings.verbose = False
    settings.tol_gap_abs = settings.tol_gap_rel = settings.tol_feas = 1e-10
    if maxtime is not None:
        settings.time_limit = maxtime
    result = cb.DefaultSolver(zero, c, matrix, rhs, cones, settings).solve()
    if result.status not in (cb.SolverStatus.Solved, cb.SolverStatus.AlmostSolved):
        return None
    return ({v.name: x for v, x in zip(model.variables, result.x)},
            result.obj_val_dual * likelihood.sample_size)

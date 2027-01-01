"""Reuse one exact affine projection across empirical covariate tables."""

from collections import Counter
from dataclasses import dataclass
from importlib.util import find_spec
from itertools import product
from math import isfinite, lcm, prod

import numpy as np
import pandas as pd

from ..exceptions import UnsupportedModelError
from .directional import _project_affine, _symbolic_model, _timed


def _derive_strata(request):
    """Derive all selected supports under one worker and time budget."""
    spec, patterns = request
    return {"projections": [
        (indices, _project_support(spec, indices)) for indices in patterns
    ]}


def _project_support(spec, indices):
    model, _, _, _ = _symbolic_model(spec, table_indices=indices)
    if not model.is_linear:
        raise UnsupportedModelError("Conditional program is nonlinear")
    try:
        bounds = _project_affine(model)
    except ValueError as exc:
        if "Infeasible linear model" not in str(exc):
            raise
        raise UnsupportedModelError("Empty compatibility region") from exc
    rows = list(bounds.lower_certificates + bounds.upper_certificates)
    for condition in bounds.compatibility_equalities + bounds.compatibility_inequalities:
        if not hasattr(condition, "lhs"):
            raise UnsupportedModelError("Empty compatibility region")
        expr = (condition.lhs - condition.rhs).expand()
        rows.append((expr.subs(dict.fromkeys(bounds.symbols, 0)),
                     *(expr.coeff(symbol) for symbol in bounds.symbols)))
    # One positive multiplier preserves comparisons between all certificates.
    scale = lcm(*(int(value.q) for row in rows for value in row))
    return dict(matrix=[[int(value * scale) for value in row] for row in rows],
                scale=scale, lower=len(bounds.lower_certificates),
                upper=len(bounds.upper_certificates), eq=len(bounds.compatibility_equalities))


@dataclass(frozen=True)
class StratumFormula:
    columns: tuple
    shape: tuple
    split_root: bool
    projections: list

    def counts(self, frame, groups):
        """Count cells in the projection's order, including unobserved cells."""
        codes = groups.ngroup().to_numpy()
        size = groups.ngroups
        cells = np.ravel_multi_index(
            tuple(frame[col].to_numpy(dtype=int) for col in self.columns), self.shape)
        width = prod(self.shape)
        counts = np.bincount(codes * width + cells,
                             minlength=size * width).reshape(size, width)
        return counts

    def evaluate(self, frame, groups):
        """Return endpoints and a mask of strata certified by the projection."""
        counts = self.counts(frame, groups)
        size = len(counts)
        tables = [counts]
        if self.split_root:
            arms = counts.reshape(size, self.shape[0], -1)
            tables = [arms.sum(axis=2), *arms.transpose(1, 0, 2)]
        endpoints = np.zeros((size, 2))
        valid = np.zeros(size, dtype=bool)
        present = np.column_stack([table.any(axis=1) for table in tables])
        for indices, data in self.projections:
            pattern = np.zeros(len(tables), dtype=bool)
            pattern[indices] = True
            matches = (present == pattern).all(axis=1)
            if matches.any():
                selected = [tables[i][matches] for i in indices]
                endpoints[matches], valid[matches] = self._evaluate_support(selected, data)
        return endpoints, valid

    @staticmethod
    def _evaluate_support(tables, data):
        # Multiply by all table totals. Use Python integers if an int64 dot
        # product could overflow. This keeps feasibility exact even at ties.
        limit = max(sum(abs(x) for x in row) for row in data["matrix"])
        totals = [t.sum(axis=1, keepdims=True) for t in tables]
        bound = max(limit, data["scale"]) * prod(int(n.max()) for n in totals)
        dtype = object if bound > np.iinfo(np.int64).max else np.int64
        denominator = np.prod(np.stack(totals), axis=0, dtype=dtype)
        valid = denominator[:, 0] > 0
        parts = [denominator]
        for table, n in zip(tables, totals):
            parts.append(table * (denominator // np.maximum(n, 1)))
        values = np.hstack(parts) @ np.asarray(data["matrix"], dtype=dtype).T
        a = data["lower"]
        b = a + data["upper"]
        c = b + data["eq"]
        lower = values[:, :a].max(axis=1)
        upper = values[:, a:b].min(axis=1)
        valid &= (values[:, b:c] == 0).all(axis=1)
        valid &= (values[:, c:] >= 0).all(axis=1)
        valid &= lower <= upper
        divisor = np.maximum(denominator, 1) * data["scale"]
        # Divide before floating conversion, including when both integer
        # operands exceed the largest representable float.
        endpoints = np.column_stack((lower, upper)) / divisor
        return endpoints.astype(float), valid


def _support_patterns(raw, covariates, root, levels, ci):
    """Keep search bounded even when many subsets of root levels are possible."""
    if root is None:
        return [(0,)]
    codes = raw.groupby(covariates, observed=True, dropna=False, sort=False).ngroup()
    counts = np.bincount(codes.to_numpy() * levels + raw[root].to_numpy(dtype=int),
                         minlength=(codes.max() + 1) * levels).reshape(-1, levels)
    frequency = Counter((0, *(i + 1 for i, count in enumerate(row) if count))
                        for row in counts)
    patterns = [pattern for pattern, _ in frequency.most_common(4)]
    if ci and levels == 2:
        # Subsampling may lose either arm, even with full original support.
        for arm in (1, 2):
            if (0, arm) not in frequency:
                patterns.append((0, arm))
    return patterns


def prepare_formula(context, options):
    """Spend symbolic setup time only when enough evaluations can reuse it."""
    mode = options.get("strata_solver", "auto")
    if mode not in ("auto", "numeric", "symbolic"):
        raise ValueError("strata_solver must be auto, numeric or symbolic")
    base = context._default_bounder
    if (mode == "numeric" or options.get("return_dgps") or base.estimand is None
            or getattr(base, "_has_denominator", False)
            or options.get("ci_method", "auto") not in ("auto", "recentered_subsampling")):
        return None
    operations = context._operation_log
    sources = [s for s in operations if s["method"] in ("load_data", "read_data")]
    if len(sources) != 1 or sources[0]["method"] != "read_data":
        return None
    source = sources[0]
    data = source["kwargs"]
    raw, covariates = data["raw"], data["covariates"]
    if not covariates or not data["categorical"] or raw.empty or find_spec("cdd") is None:
        return None
    columns = [col for col in raw if col not in covariates]
    if not columns or set(columns) != base.dag.V or not raw.columns.is_unique:
        return None
    sizes = base.number_values
    roots = [col for col in columns if not base.dag.find_parents(col)]
    split = len(roots) == 1 and len(columns) > 1
    if split:
        columns.remove(roots[0])
        columns.insert(0, roots[0])
    shape = tuple(sizes[col] for col in columns)
    groups = len(raw.drop_duplicates(subset=covariates))
    evaluations = groups * (1 + int(options.get("nsamples", 1000)) if options.get("ci") else 1)
    if mode == "auto" and evaluations < 64:
        return None
    if prod(shape) > 256 or groups * prod(shape) > 2_000_000:
        return None
    for col in columns:
        if raw[col].isna().any() or not raw[col].isin(range(sizes[col])).all():
            return None
    timeout = float(options.get("symbolic_timeout", min(300, max(2, evaluations * .005))))
    if not isfinite(timeout) or timeout < 0:
        raise ValueError("symbolic_timeout must be finite and nonnegative")
    if options.get("maxtime") is not None:
        timeout = min(timeout, options["maxtime"])
    if timeout <= 0:
        return None
    # A synthetic complete table establishes only the symbolic cell order.
    # No sample count is fixed during projection.
    template = pd.DataFrame(product(*(range(n) for n in shape)), columns=columns)
    steps = [dict(s, kwargs={"raw": template}) if s is source else s for s in operations]
    spec = (base.dag, sizes, context._response_formulation, context._max_parameters,
            steps, options.get("limits", (None, None)), None, False)
    verbose = options.get("verbose_result", True)
    if verbose:
        print(f"Deriving shared stratum bounds (up to {timeout:g} seconds)...", flush=True)
    if data.get("adjustment") == "gcomp":
        patterns = [tuple(range(1 + (shape[0] if split else 0)))]
    else:
        patterns = _support_patterns(raw, covariates, columns[0] if split else None,
                                     shape[0], options.get("ci"))
    if options.get("_full_envelope"):
        full = tuple(range(1 + (shape[0] if split else 0)))
        if full not in patterns:
            patterns.append(full)
    projection = _timed((spec, patterns), timeout, verbose, derive=_derive_strata)
    if "fallback" in projection:
        if verbose:
            print(f"{projection['fallback']}. Using numerical strata.", flush=True)
        return None
    return StratumFormula(tuple(columns), shape, split, projection["projections"])


def crossfit_endpoints(formula, raw, covariates, seed):
    """Select each affine branch on the opposite half of its group.

    Evaluate on independent rows. In a held-out arm with no rows, use the
    least favorable coefficient over its probability simplex. This estimates
    conservative endpoints in expectation, not an exact unbiased optimum.
    """
    full = tuple(range(1 + (formula.shape[0] if formula.split_root else 0)))
    data = next(d for indices, d in formula.projections if tuple(indices) == full)
    n_lower = data["lower"]
    rows = np.asarray(data["matrix"][:n_lower + data["upper"]], float) / data["scale"]
    rng = np.random.default_rng(seed)
    estimates = np.zeros(2)
    missing = 0
    for _, group in raw.groupby(covariates, sort=False, observed=True, dropna=False):
        cells = np.ravel_multi_index(
            tuple(group[c].to_numpy(dtype=int) for c in formula.columns), formula.shape)
        halves = np.array_split(rng.permutation(cells), 2)
        tables = []
        for half in halves:
            counts = np.bincount(half, minlength=prod(formula.shape))
            if formula.split_root:
                arms = counts.reshape(formula.shape[0], -1)
                tables.append([arms.sum(axis=1), *arms])
            else:
                tables.append([counts])
        for i in range(2):
            if not len(halves[i]):
                continue
            train = tables[1-i]
            # Empty training cells affect selection only. Any one of the
            # global supporting hyperplanes is valid on compatible tables.
            p = np.concatenate([t / t.sum() if t.sum() else np.full(len(t), 1 / len(t))
                                for t in train])
            scores = rows[:, 0] + rows[:, 1:] @ p
            chosen = rows[[scores[:n_lower].argmax(),
                           n_lower + scores[n_lower:].argmin()]]
            value = chosen[:, 0].copy()
            start = 1
            for test in tables[i]:
                block = chosen[:, start:start + len(test)]
                if test.sum():
                    value += block @ (test / test.sum())
                else:
                    missing += 1
                    value += [block[0].min(), block[1].max()]
                start += len(test)
            estimates += len(halves[i]) / len(raw) * value
    return dict(lower=float(estimates[0]), upper=float(estimates[1]),
                empty_validation_arms=missing, folds=2, seed=seed,
                crossed=bool(estimates[0] > estimates[1]))


def solve_adjusted(context, args, options):
    """Keep replay, diagnostics and the optional held-out estimate solve-local."""
    from ..backends.scip_workers import WorkerGroup

    base = context._default_bounder
    if getattr(base, "_has_denominator", False):
        raise UnsupportedModelError("Cannot average conditional or ratio bounds across strata")
    if getattr(base.estimand, "_product", False):
        raise UnsupportedModelError("Cannot average a product of marginal probabilities "
                                    "across strata. Joint events can be supplied with p().")
    target = options.get("covariate_target", "fixed")
    if target not in ("fixed", "population"):
        raise ValueError("covariate_target must be fixed or population")
    projection = options.get("ci") and options.get("ci_method") == "projection"
    if not projection and "covariate_support" in options:
        raise ValueError("covariate_support applies only to population projection")
    crossfit = options.pop("crossfit", False)
    if crossfit and (options.get("ci") or options.get("strata_solver") == "numeric"):
        raise ValueError("crossfit=True requires a separate symbolic point solve without ci")
    with WorkerGroup():
        if projection:
            from .stratum_projection import solve_stratum_projection
            return solve_stratum_projection(context, *args, **options)
        if crossfit:
            options["strata_solver"] = "symbolic"
            options["_full_envelope"] = True
        from .directional import SUBSAMPLE_OPTIONS
        from .stratum_delta import empirical_delta

        method = options.get("ci_method", "auto")
        explicit = method in ("delta", "directional_delta")
        controls = SUBSAMPLE_OPTIONS.intersection(options)
        if options.get("ci") and explicit and controls:
            raise ValueError(f"Subsampling options conflict with {method}")
        try_delta = options.get("ci") and (explicit or method == "auto") and not controls
        settings = options
        if try_delta:
            if args:
                raise ValueError("Use keyword arguments for covariate inference")
            settings = dict(options, ci_method="auto")
            if settings.get("strata_solver", "auto") == "auto":
                settings["strata_solver"] = "symbolic"
            settings.setdefault("symbolic_timeout", 300)
        formula = prepare_formula(context, settings)
        if try_delta:
            source = next(s["kwargs"] for s in context._operation_log if s["method"] == "read_data")
            try:
                result = empirical_delta(formula, source, target, options)
            except UnsupportedModelError as error:
                if explicit:
                    raise
                options["_symbolic_fallback"] = str(error)
                options["ci_method"] = "recentered_subsampling"
                if options.get("verbose_result", True):
                    print(f"{error}. Using corrected subsampling.", flush=True)
            else:
                if options.get("verbose_result", True):
                    print(f"Adjusted bounds [{result['point lb dual']}, {result['point ub dual']}]")
                    print(f"Inference uses {result['ci method']}. "
                          f"{result['inference']['coverage_note']}")
                return result
        if crossfit and formula is None:
            raise UnsupportedModelError("Cross-fitting requires a complete affine projection")
        options["_strata_formula"] = formula
        result = context._solve(*args, **options)
    if crossfit:
        source = next(step["kwargs"] for step in context._operation_log
                      if step["method"] == "read_data")
        result["crossfit"] = crossfit_endpoints(
            formula, source["raw"], source["covariates"], options.get("seed", 0))
    return result

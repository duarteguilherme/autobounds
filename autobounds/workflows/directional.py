"""Directional inference for symbolic envelopes of raw multinomial tables."""
from collections import Counter
from dataclasses import replace
from fractions import Fraction
from itertools import product
import json
from math import isfinite, log, prod, sqrt
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
import warnings

import numpy as np

from ..exceptions import UnsupportedModelError
from .projection import _arms


SUBSAMPLE_OPTIONS = {
    "subsample_size", "subsample_rate", "rep_seeds", "return_rep_seeds",
    "return_subsample_dfs", "failure_policy", "finite_population_correction",
    "ci_workers", "executions",
}


def _tables(problem, operations):
    """Factor one observed exogenous root into its margin and conditional arms.

    For iid sampling their first-order errors are uncorrelated. Each conditional
    response law equals the intervention law by independence of the root.
    """
    tables = []
    sizes = problem.number_values

    def append(raw, fixed):
        nodes = tuple(raw.columns)
        if not nodes or not set(nodes) <= problem.dag.V or not raw.columns.is_unique:
            raise UnsupportedModelError("Expected distinct observed graph variables")
        counts = Counter(raw.itertuples(index=False, name=None))
        shape = [range(sizes[v]) for v in nodes]
        if len(counts) != prod(map(len, shape)):
            raise UnsupportedModelError("An empirical table has empty cells")
        cells = list(product(*shape))
        if any(not counts[c] for c in cells):
            raise UnsupportedModelError("Incomplete categorical support")
        world = ",".join(f"{v}={x}" for v, x in fixed.items())
        suffix = f"({world})" if world else ""
        events = ["&".join(f"{v}{suffix}={x}" for v, x in zip(nodes, c)) for c in cells]
        tables.append((events, [counts[c] for c in cells]))

    for step in operations:
        if step["method"] not in ("read_data", "load_data"):
            continue
        data = step["kwargs"]
        if (data.get("cond") or data.get("covariates") or data.get("raw") is None
                or data.get("summary") is not None or data.get("inference")
                or data.get("model") is not None or not data.get("categorical", True)):
            raise UnsupportedModelError("Directional inference requires raw discrete tables")
        for fixed, raw in _arms(data, sizes):
            roots = [v for v in raw if v in problem.dag.V and not problem.dag.find_parents(v)]
            if not fixed and len(roots) == 1 and len(raw.columns) > 1:
                root = roots[0]
                append(raw[[root]], {})
                for level in range(sizes[root]):
                    append(raw.loc[raw[root] == level].drop(columns=root), {root: level})
            else:
                append(raw, fixed)
    if not tables:
        raise UnsupportedModelError("No raw data")
    return tables


def _symbolic_model(spec, *, table_indices=None):
    """Keep probabilities symbolic until after the joint affine check."""
    from ..Bounder import Bounder
    from ..Q import Query

    dag, sizes, formulation, maximum, operations, limits, kappa, vertex_delta = spec
    problem = Bounder(dag, sizes, response_formulation=formulation, max_parameters=maximum)
    tables = _tables(problem, operations)
    if table_indices is not None:
        # Retain the observed root margin. An absent arm contributes no
        # conditional constraints, so its response distribution stays free.
        tables = [tables[i] for i in table_indices]
    for step in operations:
        if step["method"] not in ("read_data", "load_data"):
            getattr(problem, step["method"])(*step["args"], **step["kwargs"])
    if problem.estimand is None:
        raise UnsupportedModelError("Missing estimand")
    names = []
    reserved = {name for _, name in problem.parameters}
    probabilities = {}
    for events, counts in tables:
        total = sum(counts)
        for event, count in zip(events, counts):
            name = f"_ab_cell_{len(names)}"
            while name in reserved:
                name += "_"
            names.append(name)
            probabilities[name] = Fraction(count, total)
            problem.add_parameter(name)
            # Keep explicit rows even when an exclusion forces a cell to zero.
            row = Query(name) - problem.p(event)
            problem.constraints.append(row._event + [(1, ["=="])])
    model = problem.write_program().compile(limits, eliminate_zeros=False).without_tautologies()
    variables = tuple(replace(v, kind="parameter", label=v.name)
                      if v.name in probabilities else v for v in model.variables)
    model = replace(model, variables=variables)
    if [p.name for p in model.parameters] != names:
        raise UnsupportedModelError("Symbolic cell order could not be verified")
    return model, problem, tables, probabilities


def _project_affine(model):
    from ..backends.cdd_polyhedral import CddPolyhedralBackend

    bounds = CddPolyhedralBackend().solve(model)
    if not (bounds.complete and bounds.sharp and bounds.lower_certificates
            and bounds.upper_certificates):
        raise UnsupportedModelError("No complete finite affine envelopes")
    return bounds


def _derive(spec):
    model, problem, tables, probabilities = _symbolic_model(spec)
    kappa, vertex_delta = spec[-2:]
    if not model.is_linear:
        from .symbolic_delta import nonlinear_envelope
        return nonlinear_envelope(model, problem, [c for _, c in tables], kappa,
                                  vertex_delta=vertex_delta)
    if vertex_delta:
        raise UnsupportedModelError("vertex_delta requires a multilinear target")
    bounds = _project_affine(model)
    values = {p: probabilities[str(p)] for p in bounds.symbols}
    violations = _violations(bounds, values)
    return dict(counts=[counts for _, counts in tables], violations=violations,
                lower=np.asarray(bounds.lower_certificates, float).tolist(),
                upper=np.asarray(bounds.upper_certificates, float).tolist())


def _violations(bounds, values):
    # The affine envelopes extend outside the observable polytope. Keep
    # their values separate from the exact empirical compatibility check.
    return {
        "equalities": sum(not c.xreplace(values) for c in bounds.compatibility_equalities),
        "inequalities": sum(not c.xreplace(values) for c in bounds.compatibility_inequalities),
        "crossed_endpoints": bool(bounds.lower.xreplace(values) > bounds.upper.xreplace(values)),
    }


def _worker(path, spec, derive):
    try:
        result = derive(spec)
    except (UnsupportedModelError, ImportError) as error:
        result = {"fallback": str(error)}
    except (ValueError, RuntimeError) as error:
        result = {"error": str(error)}
    Path(path).write_text(json.dumps(result, allow_nan=False))


def _timed(spec, timeout, verbose=False, *, derive=_derive):
    """Terminate native hull enumeration, even if it never returns to Python."""
    if timeout == 0:
        return {"fallback": "Symbolic search disabled"}
    with TemporaryDirectory() as directory:
        path = Path(directory) / "envelopes.json"
        worker = get_context("spawn").Process(target=_worker, args=(path, spec, derive))
        started = monotonic()
        deadline = started + timeout
        worker.start()
        try:
            while worker.is_alive():
                remaining = deadline - monotonic()
                if remaining <= 0:
                    return {"fallback": f"Symbolic search exceeded {timeout:g} seconds"}
                worker.join(min(30, remaining) if verbose else remaining)
                if verbose and worker.is_alive() and monotonic() < deadline:
                    elapsed = monotonic() - started
                    print(f"Still deriving symbolic bounds ({elapsed:.0f} seconds elapsed).",
                          flush=True)
            if worker.exitcode:
                raise RuntimeError(f"Symbolic worker exited with code {worker.exitcode}")
            result = json.loads(path.read_text())
            if "error" in result:
                raise RuntimeError(result["error"])
            return result
        finally:
            if worker.is_alive():
                worker.kill()
            worker.join()
            worker.close()


def _select(certificates, counts, kappa):
    """Standardize gaps by their contrast SE, preserving covariance and exact ties."""
    rows = np.asarray(certificates, dtype=float)
    values = rows[:, 0].copy()
    scores = rows[:, 1:].copy()
    offset = 0
    for table in counts:
        n = sum(table)
        p = np.asarray(table) / n
        cols = scores[:, offset:offset+len(p)]
        mean = cols @ p
        values += mean
        cols -= mean[:, None]
        cols *= np.sqrt(p/n)
        offset += len(p)
    best = int(values.argmax())
    gaps = values[best] - values
    se = np.linalg.norm(scores - scores[best], axis=1)
    keep = gaps <= kappa * se + 1e-12
    return float(values[best]), scores[keep]


def _intervals(envelope, draws, seed, kappa):
    """Use one-sided inward errors with Bonferroni allocation across endpoints."""
    counts = envelope["counts"]
    n_min = min(map(sum, counts))
    if kappa is None:
        kappa = sqrt(log(n_min))
    # Vertex envelopes minimize for L and maximize for U, the reverse of
    # affine dual certificates. Their directional derivatives reverse too.
    sign = -1 if envelope.get("vertices") else 1
    lower, left = _select(sign*np.asarray(envelope["lower"]), counts, kappa)
    negative_upper, right = _select(-sign*np.asarray(envelope["upper"]), counts, kappa)
    lower *= sign
    negative_upper *= sign
    if sign < 0:
        # For L=min f_j and any true minimizer i, L(hat p)-L(p) is at
        # most f_i(hat p)-f_i(p). The same holds for -U. Taking the
        # largest marginal cutoff protects against unknown local gaps.
        from statistics import NormalDist
        scales = np.array([np.linalg.norm(g, axis=1).max() for g in (left, right)])
        critical = {q: NormalDist().inv_cdf(q)*scales for q in (.975, .99)}
    else:
        rng = np.random.default_rng(seed)
        errors = np.empty((draws, 2))
        batch = max(1, min(1024, 1000000 // max(len(left), len(right), left.shape[1])))
        for start in range(0, draws, batch):
            chunk = errors[start:start+batch]
            noise = rng.standard_normal((len(chunk), left.shape[1]))
            for col, gradients in enumerate((left, right)):
                chunk[:, col] = np.max(noise @ gradients.T, axis=1)
        critical = {q: np.maximum(0., np.quantile(errors, q, axis=0, method="higher"))
                    for q in (.975, .99)}
    result = {f"point {side} {kind}": value for kind in ("dual", "primal")
              for side, value in (("lb", lower), ("ub", -negative_upper))}
    for q, lo, hi in ((.975, "2.5%", "97.5%"), (.99, "1%", "99%")):
        a, b = critical[q]
        result[f"{lo} lb bounds"] = float(lower - a)
        result[f"{hi} ub bounds"] = float(-negative_upper + b)
    result["ci method"] = "vertex_delta" if sign < 0 else "directional_delta"
    family = envelope.get("family", "affine")
    result["inference"] = dict(
        envelope=family,
        method=result["ci method"], selection="near_binding", kappa=kappa,
        calibration="largest_marginal" if sign < 0 else "gaussian_max",
        draws=0 if sign < 0 else draws,
        selected_lower=len(left), selected_upper=len(right),
        total_lower=len(envelope["lower"]), total_upper=len(envelope["upper"]),
        uniform_coverage_guaranteed=False,
        assumptions=[f"Fixed finite {family} envelopes with locally stable branches", "Independent multinomial samples",
                     "Stable positive cell probabilities and regular Gaussian critical values"],
        coverage_note="Uniform coverage is not guaranteed. Sparse cells can distort calibration.",
    )
    return result


def try_directional(context, options):
    """Return inference or a reason for the general subsampling path."""
    if context._has_covariates:
        return None, "Stratified inference uses subsampling"
    timeout = float(options.get("symbolic_timeout", 300))
    if not isfinite(timeout) or timeout < 0:
        raise ValueError("symbolic_timeout must be finite and nonnegative")
    kappa = options.get("kappa")
    if kappa is not None and (not isfinite(kappa) or kappa < 0):
        raise ValueError("kappa must be finite and nonnegative")
    draws = int(options.get("nsamples", 10000))
    if draws < 1:
        raise ValueError("nsamples must be positive")
    verbose = options.get("verbose_result", True)
    base = context._default_bounder
    spec = (base.dag, base.number_values, context._response_formulation,
            context._max_parameters, context._operation_log,
            options.get("limits", (None, None)), kappa, options.get("ci_method") == "vertex_delta")
    if verbose and timeout:
        print(f"Checking for exact symbolic bounds (up to {timeout:g} seconds)...", flush=True)
    envelope = _timed(spec, timeout, verbose)
    if "fallback" in envelope:
        return None, envelope["fallback"]
    if verbose:
        if envelope.get("vertices"):
            print("Found multilinear bounds. Using conservative vertex-wise delta inference.",
                  flush=True)
        else:
            print(f"Found {envelope.get('family', 'affine')} bounds. Running Fang–Santos "
                  f"directional delta inference with {draws:,} Gaussian draws.", flush=True)
    return finish_directional(context, envelope, draws, options.get("seed"), kappa, verbose), None


def finish_directional(context, envelope, draws, seed, kappa, verbose):
    """Calibrate a verified envelope and report its compatibility diagnostics."""
    result = _intervals(envelope, draws, seed, kappa)
    violations = envelope["violations"]
    compatible = not any(violations.values())
    result["empirically_compatible"] = compatible
    result["inference"]["compatibility_violations"] = violations
    result["inference"]["model_test_performed"] = False
    if not compatible:
        message = (
            "The empirical probabilities violate model restrictions. Sampling variation "
            "can cause this. The reported endpoints are symbolic estimates outside the "
            "model's compatibility region. No statistical test was performed. "
            "Formal model testing is planned through Ablation."
        )
        if violations["crossed_endpoints"]:
            message += " The estimated lower endpoint exceeds the upper endpoint."
        warnings.warn(message, UserWarning, stacklevel=3)
    result["sample size n"] = sum(len(s["kwargs"]["raw"]) for s in context._operation_log
                                  if s["method"] in ("read_data", "load_data"))
    if verbose:
        label = "Point bounds" if compatible else "Symbolic endpoint estimates"
        print(f"{label} [{result['point lb dual']}, {result['point ub dual']}]")
        if envelope.get("family") == "fractional":
            print("The ratio denominator must stay away from zero.")
        if envelope.get("vertices"):
            print("Vertex feasibility must remain stable. Coverage can be conservative at ties.")
        print("Assumes independent multinomial samples and stable cell probabilities.")
        print(result["inference"]["coverage_note"])
    return result

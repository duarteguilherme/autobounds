"""Paired one-sided inference for a continuous ATE on a prespecified grid."""

from math import isfinite
from time import monotonic

import numpy as np

from ..backends.scip_workers import WorkerGroup
from ..exceptions import UnsupportedModelError
from .directional import SUBSAMPLE_OPTIONS, _derive, _timed, finish_directional


def _derive_pair(specs):
    """Derive both affine envelopes under a single worker deadline."""
    results = []
    for spec in specs:
        result = _derive(spec)
        if result.get("family", "affine") != "affine" or result.get("vertices"):
            raise UnsupportedModelError("Joint continuous inference needs affine envelopes")
        results.append(result)
    if results[0]["counts"] != results[1]["counts"]:
        raise RuntimeError("Continuous endpoint models use different sampling tables")
    return {"endpoints": results}


def _spec(problem, options):
    base = problem._default_bounder
    return (base.dag, base.number_values, problem._response_formulation,
            problem._max_parameters, problem._operation_log,
            options.get("limits", (None, None)), options.get("kappa"), False)


def paired_intervals(problems, options):
    """Use common multinomial shocks or identical row subsamples for both objectives."""
    method = options.get("ci_method", "auto")
    if method not in ("auto", "directional_delta", "recentered_subsampling"):
        raise UnsupportedModelError("Fixed-grid joint bounds support directional_delta "
                                    "or recentered_subsampling")
    if options.get("return_dgps"):
        raise UnsupportedModelError("Request endpoint models in a separate point solve")
    settings = dict(options, verbose_result=False)
    verbose = options.get("verbose_result", True)
    if settings.get("seed") is None and settings.get("rep_seeds") is None:
        settings["seed"] = int(np.random.SeedSequence().entropy)
    if isinstance(settings.get("seed"), (np.random.Generator, np.random.BitGenerator)):
        settings["seed"] = int(np.random.default_rng(settings["seed"]).integers(2**63))
    if "alpha" in options and options["alpha"] not in (.05, .02):
        raise ValueError("Fixed-grid inference reports only 95% and 98% intervals")
    controls = SUBSAMPLE_OPTIONS.intersection(options)
    if method == "directional_delta" and controls:
        raise ValueError("Subsampling options conflict with directional_delta")
    if int(options.get("nsamples", 1000)) < 1:
        raise ValueError("nsamples must be positive")

    if method != "recentered_subsampling" and not controls:
        timeout = float(options.get("symbolic_timeout", 300))
        kappa = options.get("kappa")
        if not isfinite(timeout) or timeout < 0:
            raise ValueError("symbolic_timeout must be finite and nonnegative")
        if kappa is not None and (not isfinite(kappa) or kappa < 0):
            raise ValueError("kappa must be finite and nonnegative")
        if verbose and timeout:
            print(f"Checking both fixed-grid objectives (up to {timeout:g} seconds)...",
                  flush=True)
        if problems[0]._has_covariates:
            # The stratified workflow normalizes each conditional table itself.
            deadline = monotonic() + timeout
            try:
                raw = next(step["kwargs"]["raw"] for step in problems[0]._operation_log
                           if step["method"] == "read_data")
                if method == "auto" and raw.value_counts(dropna=False).min() < 5:
                    raise UnsupportedModelError("Sparse groups have a cell with fewer than five rows")
                return tuple(p.solve(**dict(settings, ci_method="directional_delta",
                                            symbolic_timeout=max(0, deadline - monotonic())))
                             for p in problems)
            except UnsupportedModelError as exc:
                reason = str(exc)
                if monotonic() >= deadline:
                    settings["strata_solver"] = "numeric"
                else:
                    settings["symbolic_timeout"] = max(0, (deadline - monotonic()) / 2)
        else:
            pair = _timed([_spec(p, settings) for p in problems], timeout, verbose,
                          derive=_derive_pair)
            if "fallback" not in pair:
                draws = int(settings.get("nsamples", 10000))
                return tuple(finish_directional(p, envelope, draws, settings["seed"], kappa, False)
                             for p, envelope in zip(problems, pair["endpoints"]))
            reason = pair["fallback"]
        if method == "directional_delta":
            raise UnsupportedModelError(reason)
        settings["_symbolic_fallback"] = reason
        if verbose:
            print(f"{reason}. Using paired corrected subsampling.", flush=True)

    settings["ci_method"] = "recentered_subsampling"
    # Allow each problem to handle failed draws under the requested policy.
    with WorkerGroup():
        return tuple(p.solve(**settings) for p in problems)


def describe_pair(out, lower, upper, support):
    """Combine the inward tails by Bonferroni, keeping endpoint diagnostics."""
    span = support[1] - support[0]
    for low, high in (("2.5%", "97.5%"), ("1%", "99%")):
        lo, hi = f"{low} lb bounds", f"{high} ub bounds"
        out[lo] = float(np.maximum(-span, out[lo]))
        out[hi] = float(np.minimum(span, out[hi]))
    if lower["ci method"] != upper["ci method"]:
        raise RuntimeError("Mismatched continuous inference methods")
    for result in (lower, upper):
        # Unavailable discrete projections should not be recommended to callers.
        info = result["inference"]
        info.pop("alternatives", None)
        info["documentation"] = "docs/continuous-outcomes.md"
    if "empirically_compatible" in lower:
        out["empirically_compatible"] = all(r["empirically_compatible"] for r in (lower, upper))
    out["inference"] = dict(
        method=lower["ci method"], target="fixed_grid_outer_bounds",
        paired=True, calibration="bonferroni", uniform_coverage_guaranteed=False,
        lower=lower["inference"], upper=upper["inference"],
        coverage_note="One-sided errors are allocated across the two outer endpoints. "
                      "Requires fixed edges covering both potential outcomes and valid "
                      "endpoint approximations. Uniform coverage is not guaranteed.")
    if "covariate_target" in lower["inference"]:
        out["inference"]["covariate_target"] = lower["inference"]["covariate_target"]
    for key in ("unresolved_draws", "fallback_draws"):
        if key in lower:
            out["inference"][key] = dict(lower=lower[key], upper=upper[key])

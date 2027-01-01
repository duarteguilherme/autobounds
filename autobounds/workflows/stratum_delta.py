"""Delta inference for fixed finite strata with empirical conditional laws."""

from math import isfinite, log, sqrt
from statistics import NormalDist
import warnings

import numpy as np

from ..exceptions import UnsupportedModelError
from .gcomp_delta import envelope, logit_gradient


def empirical_delta(formula, source, target, options):
    """Propagate independent within-group scores and optional share uncertainty."""
    if formula is None:
        raise UnsupportedModelError("Empirical delta requires a shared affine formula")
    frame = source["raw"]
    groups = frame.groupby(source["covariates"], sort=False, observed=True, dropna=False)
    counts = formula.counts(frame, groups)
    method = options.get("ci_method", "auto")
    if not counts.size or counts.min() == 0:
        raise UnsupportedModelError("Empirical delta requires complete cell support in every group")
    if counts.min() < 5:
        if method == "auto":
            raise UnsupportedModelError("Sparse groups have fewer than five observations in a cell")
        warnings.warn("Sparse cells can distort delta inference. Consider ci_method='projection'.",
                      UserWarning, stacklevel=3)
    roots = formula.shape[0] if formula.split_root else 0
    tables = [counts]
    if roots:
        arms = counts.reshape(len(counts), roots, -1)
        tables = [arms.sum(axis=2), *arms.transpose(1, 0, 2)]
    # Full positive support in every stratum implies one common pattern.
    endpoints, valid = formula._evaluate_support(tables, formula.projections[0][1])
    if not valid.all():
        raise UnsupportedModelError("Empirical tables violate conditional compatibility")
    n = len(frame)
    sizes = counts.sum(axis=1)
    weights = sizes / n
    probabilities = counts / sizes[:, None]
    sides = envelope(formula, probabilities)
    kappa = sqrt(log(n)) if options.get("kappa") is None else float(options["kappa"])
    if not isfinite(kappa) or kappa < 0:
        raise ValueError("kappa must be finite and nonnegative")
    point = weights @ endpoints
    signed = endpoints * [1, -1]
    # Share scores are orthogonal to conditional scores. Their Gaussian
    # limits can therefore be simulated independently, even at ties.
    composition = (signed - weights @ signed) * np.sqrt(weights[:, None] / n)
    if target == "fixed":
        composition[:] = 0
    variance = (composition**2).sum(axis=0)
    ties = np.zeros(2, dtype=int)
    active = []
    for i, p in enumerate(probabilities):
        selected = []
        for side, (values, coefficients) in enumerate(sides):
            # Logit derivative = p times the centered multinomial influence.
            # Whiten each cell so iid standard normals give the correct law.
            slopes = logit_gradient(p, coefficients, roots) / np.sqrt(counts[i])
            best = values[i].argmax()
            distance = np.linalg.norm(slopes - slopes[best], axis=1)
            near = values[i, best] - values[i] <= kappa * distance + 1e-12
            if (near & (distance > 1e-12)).any():
                ties[side] += 1
                selected.append(weights[i] * slopes[near])
            else:
                selected.append(weights[i] * slopes[[best]])
            variance[side] += selected[-1][0] @ selected[-1][0]
        active.append(selected)
    if method == "delta" and ties.any():
        raise UnsupportedModelError("Near ties require directional_delta")
    directional = method == "directional_delta" or ties.any()
    draws = int(options.get("nsamples", 10000)) if directional else 0
    if directional:
        if draws < 1:
            raise ValueError("nsamples must be positive")
        rng = np.random.default_rng(options.get("seed"))
        errors = np.zeros((draws, 2))
        for i, pair in enumerate(active):
            # Maximize separately in each group, with common shocks for
            # both endpoints. This avoids enumerating combinations of ties.
            batch = max(1, 500000 // max(len(pair[0]), len(pair[1]), counts.shape[1]))
            for start in range(0, draws, batch):
                chunk = errors[start:start+batch]
                noise = rng.standard_normal((len(chunk), counts.shape[1]))
                for side, slopes in enumerate(pair):
                    chunk[:, side] += (noise @ slopes.T).max(axis=1)
                if target == "population":
                    chunk += rng.standard_normal((len(chunk), 1)) * composition[i]
    result = {f"point {side} {kind}": float(value)
              for side, value in zip(("lb", "ub"), point) for kind in ("primal", "dual")}
    for q, low, high in ((.975, "2.5%", "97.5%"), (.99, "1%", "99%")):
        cutoff = (np.maximum(0, np.quantile(errors, q, axis=0, method="higher"))
                  if directional else NormalDist().inv_cdf(q) * np.sqrt(variance))
        result[f"{low} lb bounds"] = float(point[0] - cutoff[0])
        result[f"{high} ub bounds"] = float(point[1] + cutoff[1])
    result["ci method"] = "directional_delta" if directional else "delta"
    result["sample size n"] = n
    result["strata"] = {"symbolic": len(groups), "numeric": 0}
    result["inference"] = dict(
        method=result["ci method"], covariate_target=target, adjustment="empirical",
        support=dict(groups=len(groups), minimum=int(sizes.min()), minimum_cell=int(counts.min())),
        near_tie_groups=ties.tolist(), kappa=kappa, draws=draws, uniform_coverage_guaranteed=False,
        assumptions=["Independent observations, fixed finite strata and positive cell probabilities",
                     "Compatible conditional laws and locally stable affine bounds"],
        coverage_note="Pointwise approximation. Sparse cells and local ties can distort coverage.")
    if not directional:
        result["inference"]["standard_errors"] = np.sqrt(variance).tolist()
    return result

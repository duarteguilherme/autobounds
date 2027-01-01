"""Delta inference for averages of conditional affine LP envelopes."""

from math import isfinite, log, sqrt
from statistics import NormalDist

import numpy as np

from ..exceptions import UnsupportedModelError
from .gcomp_models import FitFailure


def envelope(formula, probabilities):
    """Factor an exogenous root exactly as in the projected symbolic model."""
    data = formula.projections[0][1]
    matrix = np.asarray(data["matrix"], float) / data["scale"]
    features = probabilities
    if formula.split_root:
        joint = probabilities.reshape(len(probabilities), formula.shape[0], -1)
        margin = joint.sum(axis=2)
        if np.any(margin <= 0):
            # A zero-mass arm has no observed conditional distribution.
            return None
        conditional = joint / margin[:, :, None]
        features = np.column_stack((margin, conditional.reshape(len(joint), -1)))
    values = features @ matrix[:, 1:].T + matrix[:, 0]
    a = data["lower"]
    b = a + data["upper"]
    c = b + data["eq"]
    lower = values[:, :a].max(axis=1)
    upper = values[:, a:b].min(axis=1)
    compatible = (np.isfinite(values).all(axis=1)
                  & (np.abs(values[:, b:c]) <= 1e-9).all(axis=1)
                  & (values[:, c:] >= -1e-9).all(axis=1)
                  & (lower <= upper + 1e-9))
    if not compatible.all():
        raise FitFailure(f"Predicted probabilities violate causal compatibility "
                         f"at {int((~compatible).sum())} rows")
    return ((values[:, :a], matrix[:a, 1:]), (-values[:, a:b], -matrix[a:b, 1:]))


def logit_gradient(p, coefficients, roots):
    """All cell logit derivatives, including conditional normalization."""
    if not roots:
        return p * (coefficients - coefficients @ p[:, None])
    cells = p.reshape(roots, -1)
    margin = cells.sum(axis=1)
    conditional = cells / margin[:, None]
    root = coefficients[:, :roots]
    arm = coefficients[:, roots:].reshape(len(root), roots, -1)
    dm = root - root @ margin[:, None]
    dc = arm - (arm * conditional).sum(axis=2, keepdims=True)
    return (dm[:, :, None]*cells + dc*conditional).reshape(len(root), -1)


def _gradient(p, coefficients, roots):
    """Drop the baseline category for the fitted multinomial model."""
    return logit_gradient(p, coefficients, roots)[:, 1:]


def _branches(values, coefficients, p, x, roots, covariance, kappa):
    """Average single active gradients and retain separate near ties by row."""
    maxima = values.max(axis=1)
    linear = np.zeros(covariance.shape[0])
    ties = []
    for i, best in enumerate(values.argmax(axis=1)):
        logits = _gradient(p[i], coefficients, roots)
        gradients = (logits[:, :, None]*x[i]).reshape(len(logits), -1)
        contrasts = gradients - gradients[best]
        variance = ((contrasts @ covariance)*contrasts).sum(axis=1)
        near = maxima[i] - values[i] <= kappa*np.sqrt(np.maximum(variance, 0)) + 1e-12
        linear += gradients[best]
        if np.any(near & (np.abs(contrasts).max(axis=1) > 1e-12)):
            ties.append(contrasts[near])
    return maxima, linear/len(p), ties


def delta(envelopes, probabilities, design, formula, target, options):
    """Joint sandwich for coefficient and empirical composition fluctuations."""
    x, influence = design
    n = len(x)
    kappa = float(options["kappa"]) if options.get("kappa") is not None else sqrt(log(n))
    if not isfinite(kappa) or kappa < 0:
        raise ValueError("kappa must be finite and nonnegative")
    roots = formula.shape[0] if formula.split_root else 0
    influence = influence - influence.mean(axis=0)
    covariance = influence.T @ influence / n**2
    sides = [_branches(v, c, probabilities, x, roots, covariance, kappa)
             for v, c in envelopes]
    composition = np.column_stack([s[0] - s[0].mean() for s in sides])
    if target == "fixed":
        composition[:] = 0
    linear = np.column_stack([s[1] for s in sides])
    scores = composition + influence @ linear
    counts = [len(s[2]) for s in sides]
    method = options.get("ci_method", "auto")
    if method == "delta" and any(counts):
        raise UnsupportedModelError("Near ties require directional_delta")
    directional = any(counts) or method == "directional_delta"
    draws = int(options.get("nsamples", 10000)) if directional else 0
    se = np.linalg.norm(scores, axis=0)/n
    if directional:
        if draws < 1:
            raise ValueError("nsamples must be positive")
        # One joint Gaussian vector per draw preserves cross-row dependence
        # and correlation between design composition and fitted coefficients.
        joint = np.column_stack((influence, scores))
        eigenvalues, vectors = np.linalg.eigh(joint.T @ joint / n**2)
        rng = np.random.default_rng(options.get("seed"))
        noise = (rng.standard_normal((draws, len(eigenvalues))) *
                 np.sqrt(np.maximum(eigenvalues, 0))) @ vectors.T
        errors = noise[:, -2:].copy()
        for side, (_, _, ties) in enumerate(sides):
            for contrast in ties:
                errors[:, side] += (noise[:, :-2] @ contrast.T).max(axis=1)/n
    result = {}
    for q, low, high in ((.975, "2.5%", "97.5%"), (.99, "1%", "99%")):
        cutoff = (np.maximum(0, np.quantile(errors, q, axis=0, method="higher"))
                  if directional else NormalDist().inv_cdf(q)*se)
        result[f"{low} lb bounds"] = float(sides[0][0].mean() - cutoff[0])
        result[f"{high} ub bounds"] = float(-sides[1][0].mean() + cutoff[1])
    result["ci method"] = "directional_delta" if directional else "delta"
    result["inference"] = dict(
        method=result["ci method"], covariate_target=target, near_tie_rows=counts,
        kappa=kappa, draws=draws, uniform_coverage_guaranteed=False,
        assumptions=["Independent observations and a correctly specified fixed-dimensional logit",
                     "Regular interior fit and compatible conditional probabilities",
                     "Stable exposure support and valid directional approximation"],
        coverage_note="Pointwise approximation. Weak overlap and local ties can distort coverage.")
    if not directional:
        result["inference"]["standard_errors"] = se.tolist()
    return result

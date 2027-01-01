"""Conditional cell probabilities for regression standardization."""

from copy import deepcopy
from itertools import product
from math import prod

import numpy as np
import pandas as pd

from ..optional import require_optional


class FitFailure(ValueError):
    """A sample cannot support the requested conditional probability fit."""


def _design(train, predict):
    # Build one coding for both samples. Unseen categories in the training
    # sample cannot be assigned a coefficient by an unpenalized fit.
    frame = pd.concat([train, predict], ignore_index=True)
    encoded = pd.get_dummies(frame, drop_first=True, dtype=float)
    x = encoded.to_numpy(dtype=float)
    if not np.isfinite(x).all():
        raise FitFailure("Regression features must be finite")
    n = len(train)
    spread = x[:n].std(axis=0)
    if (spread == 0).any():
        raise FitFailure("Constant or unobserved regression feature")
    x = (x - x[:n].mean(axis=0)) / spread
    x = np.column_stack((np.ones(len(x)), x))
    if np.linalg.matrix_rank(x[:n]) < x.shape[1]:
        raise FitFailure("Multinomial regression design is rank deficient")
    return x[:n], x[n:]


def _logit(train, y, predict, scores):
    """Unpenalized baseline-category logit, with class-major score ordering."""
    sm = require_optional("statsmodels.api", "inference")
    x, z = _design(train, predict)
    model = sm.MNLogit(y, x)
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            fit = model.fit(disp=False, maxiter=100, warn_convergence=False)
            p = np.asarray(fit.predict(z))
            information = -model.hessian(fit.params) / len(x)
            if (not fit.mle_retvals["converged"] or not np.isfinite(p).all()
                    or np.linalg.eigvalsh(information)[0] < 1e-10):
                raise FitFailure("Unstable multinomial fit. Check separation and overlap.")
            influence = None
            if scores:
                influence = np.linalg.solve(information, model.score_obs(fit.params).T).T
    except (np.linalg.LinAlgError, FloatingPointError) as exc:
        raise FitFailure("Multinomial regression failed. Check separation and rank.") from exc
    return p, (z, influence) if scores else None


def _predict(estimator, train, y, predict, classes, scores=False):
    if len(np.unique(y)) != classes:
        raise FitFailure("Missing response class in the regression sample")
    if classes == 1:
        return np.ones((len(predict), 1)), None
    if estimator is None:
        return _logit(train, y, predict, scores)
    if hasattr(estimator, "get_params"):
        fitted = require_optional("sklearn.base", "sklearn").clone(estimator)
    else:
        fitted = deepcopy(estimator)
    try:
        fitted.fit(train.copy(), y.copy())
    except ValueError as exc:
        raise FitFailure(f"Estimator fit failed: {exc}") from exc
    labels = np.asarray(fitted.classes_)
    if labels.ndim != 1 or not np.array_equal(np.sort(labels), np.arange(classes)):
        raise ValueError("classes_ must contain each integer response label exactly once")
    probabilities = np.asarray(fitted.predict_proba(predict.copy()), dtype=float)
    if (probabilities.shape != (len(predict), classes)
            or not np.isfinite(probabilities).all() or (probabilities < 0).any()
            or (probabilities > 1).any()
            or not np.allclose(probabilities.sum(axis=1), 1, atol=1e-9, rtol=0)):
        raise ValueError("predict_proba must return finite probability rows summing to one")
    return probabilities[:, np.argsort(labels)], None


def _features(x, previous, sizes):
    indicators = {
        f"{name}={level}": np.asarray(values == level, dtype=float)
        for name, values in previous.items() for level in range(1, sizes[name])
    }
    if set(indicators).intersection(x.columns):
        raise ValueError("Covariate name conflicts with a sequential predictor")
    return x.assign(**indicators)


def predict_joint(data, train, target, columns, sizes, order, scores=False):
    """Compute the full joint table, either directly or by the chain rule."""
    x = train[data["covariates"]].reset_index(drop=True)
    z = target[data["covariates"]].reset_index(drop=True)
    estimator = data["estimator"]
    shape = tuple(sizes[c] for c in columns)
    if data["factorization"] == "joint":
        y = np.ravel_multi_index(tuple(train[c].to_numpy(dtype=int) for c in columns), shape)
        return _predict(estimator, x, y, z, prod(shape), scores)

    # Fit each conditional once and predict every possible preceding history.
    table = {(): np.ones(len(z))}
    previous = {}
    for node in order:
        model = estimator[node] if isinstance(estimator, dict) else estimator
        features = _features(x, previous, sizes)
        histories = list(table)
        stacked = pd.concat([
            _features(z, {k: np.full(len(z), v) for k, v in zip(previous, h)}, sizes)
            for h in histories
        ], ignore_index=True)
        y = train[node].to_numpy(dtype=int)
        p, _ = _predict(model, features, y, stacked, sizes[node])
        table = {
            h + (level,): table[h] * p[i*len(z):(i+1)*len(z), level]
            for i, h in enumerate(histories) for level in range(sizes[node])
        }
        previous[node] = y
    indices = [columns.index(node) for node in order]
    return np.column_stack([table[tuple(cell[i] for i in indices)]
                            for cell in product(*(range(n) for n in shape))]), None

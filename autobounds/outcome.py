"""Discrete outcome scores shared by numerical and symbolic causal models."""

from collections.abc import Mapping, Set
from fractions import Fraction
from math import isfinite
from numbers import Integral, Real

from .Q import Q


def outcome_scores(levels, values):
    """Map integer category codes to a finite, ordered vector of scores."""
    if values is None:
        return tuple(range(levels))
    if isinstance(values, (str, bytes, Mapping, Set)) or not hasattr(values, "__len__"):
        raise TypeError("outcome_values must be an ordered sequence of numeric scores")
    if len(values) != levels:
        raise ValueError(f"outcome_values requires one score for each of the {levels} levels")
    scores = []
    for value in values:
        if isinstance(value, bool) or not isinstance(value, Real):
            raise TypeError("outcome_values must contain real numbers")
        if not isfinite(value):
            raise ValueError("outcome_values must contain finite scores")
        if isinstance(value, Integral):
            value = int(value)
        elif not isinstance(value, Fraction):
            value = float(value)
        scores.append(value)
    if not isfinite(max(scores) - min(scores)):
        raise ValueError("outcome_values must have a finite range")
    return tuple(scores)


def ate_query(problem, ind, dep, scores, cond=None):
    """Construct E[s(Y(1)) - s(Y(0))] in the same conditioning population."""
    # A common offset cancels. Omit the baseline cell just as for a binary risk.
    query = None
    for level, score in enumerate(scores):
        weight = score - scores[0]
        if weight == 0:
            continue
        term = (problem.p(f"{dep}({ind}=1)={level}", cond=cond)
                - problem.p(f"{dep}({ind}=0)={level}", cond=cond))
        if weight != 1:
            term = term * Q(weight)
        query = term if query is None else query + term
    return Q(0) if query is None else query

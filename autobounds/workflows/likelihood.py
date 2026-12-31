"""A joint multinomial likelihood region for independent raw samples."""
from collections import Counter
from dataclasses import dataclass
from math import log, prod

from ..Q import Query
from ..optional import require_optional


@dataclass(frozen=True)
class LikelihoodRegion:
    """The sum of negative log masses weighted by counts cannot exceed budget."""
    counts: dict[str, int]
    budget: float
    sample_size: int


def cell_factors(event):
    """Split a complete Cartesian support, otherwise retain the polynomial.

    Every monomial must have unit coefficient and the same number of factors.
    The support is contained in the product of its coordinate projections, so
    equality of cardinalities certifies equality without expanding the product.
    """
    terms = event._event
    support = {tuple(names) for coefficient, names in terms if coefficient == 1}
    if (support and len(support) == len(terms)
            and len({len(term) for term in support}) == 1):
        groups = [sorted(set(column)) for column in zip(*support)]
        if prod(map(len, groups)) == len(support):
            return [Query([(1, [name]) for name in group]) for group in groups]
    return [event]


def add_likelihood(problem, samples, splits, alpha):
    """Encode each distinct log argument as a bounded decision variable."""
    chi2 = require_optional("scipy.stats", "inference").chi2
    budget = chi2.isf(alpha, splits)/2
    weights = Counter()
    factors = {}
    total = 0
    for fixed, raw in samples:
        if raw.empty or not raw.columns.is_unique:
            raise ValueError("KL requires nonempty raw data with unique columns")
        for v in raw:
            if not raw[v].isin(range(problem.number_values[v])).all():
                raise ValueError("Invalid category in projection data")
        total += len(raw)
        world = ','.join(f"{v}={value}" for v, value in sorted(fixed.items()))
        nodes = [f"{v}({world})" if world else v for v in raw]
        for row, count in Counter(raw.itertuples(index=False, name=None)).items():
            budget -= count*log(count/len(raw))
            cell = '&'.join(f"{v}={int(x)}" for v, x in zip(nodes, row))
            for factor in cell_factors(problem.p(cell)):
                key = tuple(sorted((c, tuple(names)) for c, names in factor._event))
                factors[key] = factor
                weights[key] += count

    named = {}
    reserved = {name for _, name in problem.parameters}
    for i, (key, factor) in enumerate(factors.items()):
        name = f"_ab_likelihood_{i}"
        while name in reserved:
            name += "_"
        problem.add_parameter(name)
        problem.add_assumption(Query([(1, [name])]), "==", factor)
        named[name] = weights[key]
    return LikelihoodRegion(named, float(budget), total)

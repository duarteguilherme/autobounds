"""Count canonical response types before allocating response tables."""
from math import prod
from operator import index

DEFAULT_MAX_PARAMETERS = 1_000_000


def prefer_marginals(dag, number_values):
    """Compare each district with a proxy for two-world response tables.

    Before the query is known, allow one pair table per parent configuration,
    plus a variable, a linking row and two coefficients per output. This is a
    workload estimate, not a bound. Stop multiplying as soon as the comparison
    is decided, even if the full count would be too large to represent.
    """
    sizes = {v: index(number_values.get(v, 2)) for v in dag.V}
    for node, size in sizes.items():
        if size < 2:
            raise ValueError(f"{node} requires at least two values")
    if any(size > 10 for size in sizes.values()):
        return True  # Full response names assume single-digit outcomes.
    joint_terms = 1
    total_estimate = 0
    for group in dag.find_c_components():
        entries = [(sizes[v], prod(sizes[p] for p in dag.find_parents_no_u(v)))
                   for v in group]
        estimate = sum(rows * k * (k + 4) for k, rows in entries)
        count = 1
        for k, rows in entries:
            if rows >= estimate.bit_length():
                return True
            count *= k ** rows
            if count > estimate:
                return True
        # A complete observation fixes one entry per node. Independent
        # districts multiply the numbers of remaining compatible types.
        total_estimate += estimate
        joint_terms *= count // prod(k for k, _ in entries)
    return joint_terms > total_estimate


def model_complexity(dag, number_values=None):
    """Count functions per node and joint types per latent component."""
    values = dict(number_values or {})
    for node in dag.V:
        size = index(values.get(node, 2))
        if size < 2:
            raise ValueError(f"{node} requires at least two values")
        values[node] = size

    functions = {}
    for node in sorted(dag.V):
        rows = prod(values[p] for p in dag.find_parents_no_u(node))
        # Even computing the integer k**rows can exhaust memory on dense DAGs.
        if rows * (values[node].bit_length() - 1) > 4096:
            raise ValueError(
                f"{node} alone requires more than 2**4096 response functions. "
                "Reduce parent cardinalities before enumeration."
            )
        functions[node] = values[node] ** rows

    components = {
        tuple(sorted(group)): prod(functions[node] for node in group)
        for group in dag.find_c_components()
    }
    return {
        "functions": functions,
        "components": components,
        "total_parameters": sum(components.values()),
    }


def check_budget(report, max_parameters):
    """Reject excessive enumeration before creating even one response list."""
    if max_parameters is None:
        return
    limit = index(max_parameters)
    if limit < 1:
        raise ValueError("max_parameters must be positive or None")
    total = report["total_parameters"]
    if total > limit:
        counts = report["components"]
        largest = max(counts, key=counts.get)
        count = str(total) if total.bit_length() < 3300 else "over 10**990"
        raise ValueError(
            f"Canonical enumeration requires {count} parameters, exceeding "
            f"max_parameters={limit}. Largest component: {', '.join(largest)}. "
            "Inspect dag.complexity(number_values), reduce cardinalities, "
            "or increase max_parameters if memory permits."
        )

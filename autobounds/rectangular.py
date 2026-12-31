"""Linear data equations for rectangular reports of discrete variables."""
from collections import defaultdict
from fractions import Fraction
from functools import lru_cache
from math import prod

from .exceptions import UnsupportedModelError
from .model import rational


def report_plan(dag, variables, *, fixed=()):
    """Find the observed inputs and response block for each reported split.

    Trace backwards until a reported parent fixes the input. Every omitted
    node on the remaining paths must belong to the queried node's district.
    This tests rectangularity on the unrestricted canonical type space,
    before imposing exclusions or within-district independence restrictions.
    """
    if isinstance(variables, str):
        variables = [v.strip() for v in variables.split(',')]
    observed = set(variables) | set(fixed)
    if not observed or not observed <= dag.V:
        raise ValueError("Specify a nonempty set of observed DAG variables")
    if any(dag.find_parents(u) for u in dag.U):
        raise ValueError("Rectangular reports require root latent variables")
    owner = {v: i for i, group in enumerate(dag.find_c_components()) for v in group}
    plan = []
    for node in dag.order:
        if node not in observed or node in fixed:
            continue
        pending = set(dag.find_parents_no_u(node))
        seen, inputs = set(), set()
        while pending:
            parent = pending.pop()
            seen.add(parent)
            if parent in observed:
                inputs.add(parent)
            elif owner[parent] != owner[node]:
                raise UnsupportedModelError(
                    f"Nonrectangular report: omitted ancestor {parent} crosses "
                    f"response blocks on the way to {node}. Use the joint formulation."
                )
            else:
                pending.update(dag.find_parents_no_u(parent) - seen)
        plan.append((node, owner[node], tuple(sorted(inputs))))
    return plan


def _joint_table(data, nodes, sizes):
    """Read a complete probability grid, aggregating repeated assignments."""
    table = defaultdict(Fraction)
    for *values, mass in data[nodes + ['prob']].itertuples(index=False, name=None):
        try:
            key = tuple(int(x) for x in values)
            probability = rational(mass)
        except (TypeError, ValueError, OverflowError, ZeroDivisionError) as exc:
            raise ValueError("Expected finite categories and probabilities") from exc
        if any(x != i or not 0 <= i < sizes[v]
               for x, i, v in zip(values, key, nodes)):
            raise ValueError("Invalid category in rectangular table")
        if probability < 0:
            raise ValueError("Probabilities must be nonnegative")
        table[key] += probability
    if len(table) != prod(sizes[v] for v in nodes):
        raise ValueError("Supply every joint cell, including explicit zero probabilities")
    total = sum(table.values())
    if abs(total - 1) > Fraction(1, 10**12):
        raise ValueError("Joint probabilities must sum to one")
    return {key: value / total for key, value in table.items()}


def automatic_rows(problem, data):
    """Prepare equations and root substitutions without mutating declarations."""
    if not data.columns.is_unique or 'prob' not in data:
        return None, []
    observed = set(data.columns) - {'prob'}
    if not observed or not observed <= problem.dag.V:
        return None, []
    sizes = problem.number_values
    if len(data) < prod(sizes[v] for v in observed):
        return None, []
    try:
        plan = report_plan(problem.dag, observed)
    except UnsupportedModelError:
        return None, []
    try:
        table = _joint_table(data, [v for v, _, _ in plan], sizes)
    except ValueError:
        # Some legacy tables are partial or unnormalized. Keep their equations.
        return None, []
    rows = _block_rows(problem, plan, table)
    # Use the same exact normalized masses for both the equations and
    # substitutions. This keeps objectives involving natural roots affine.
    roots = []
    for j, (node, block, _) in enumerate(plan):
        if (problem.dag.find_parents_no_u(node)
                or len(problem.canModel.c_comp[block]) != 1):
            continue
        masses = [Fraction(0)] * sizes[node]
        for key, mass in table.items():
            masses[key[j]] += mass
        roots.extend((problem._root_name(node, i), mass)
                     for i, mass in enumerate(masses))
    return rows, roots


def rectangular_rows(problem, data):
    """Replace leaf products by sums of response probabilities within blocks.

    Each positive path has known block masses. At a split only one block
    changes, by the observed child/parent ratio. Omit the last sibling
    because the children partition the parent. A zero child constrains the
    block but carries no information about subsequent splits.
    """
    if not data.columns.is_unique or 'prob' not in data:
        raise ValueError("Expected unique variable columns and a prob column")
    plan = report_plan(problem.dag, set(data.columns) - {'prob'})
    nodes = [v for v, _, _ in plan]
    sizes = problem.number_values
    table = _joint_table(data, nodes, sizes)
    return _block_rows(problem, plan, table)


def _block_rows(problem, plan, table):
    sizes = problem.number_values
    nodes = [v for v, _, _ in plan]
    weights = defaultdict(Fraction)
    for key, mass in table.items():
        for depth in range(len(key)+1):
            weights[key[:depth]] += mass

    @lru_cache(maxsize=None)
    def answers(node, world, value):
        # Fix reported inputs only to evaluate the response function.
        # This is not an assumption that the table was randomized.
        terms = problem.Parser.parse_expr(world, [f"{node}={value}"])
        if any(len(term) != 1 for term in terms):
            raise ValueError("Expected a single response block for this split")
        return frozenset(term[0] for term in terms)

    marginal = getattr(problem, "response_formulation", "full") == "marginal"
    if marginal:
        initial = [((), Fraction(1)) for _ in problem.canModel.c_comp]
    else:
        initial = [(frozenset(group), Fraction(1)) for group in problem.Parser.c_parameters]
    rows = {}

    def visit(prefix, blocks):
        if len(prefix) == len(nodes) or not weights[prefix]:
            return
        node, block, inputs = plan[len(prefix)]
        history = dict(zip(nodes, prefix))
        world = ','.join(f"{v}={history[v]}" for v in inputs)
        support, mass = blocks[block]
        remaining = support
        for value in range(sizes[node]):
            key = prefix + (value,)
            last = value == sizes[node]-1
            if marginal:
                # Retain the block history as events, including the inputs
                # fixed by earlier splits. The parser joins shared responses.
                target = f"{node}({world})" if world else node
                subset = support + (f"{target}={value}",)
            else:
                subset = remaining if last else support & answers(node, world, value)
            child_mass = mass * weights[key] / weights[prefix]
            if not last:
                # Preserve conflicting equalities for the feasibility check.
                if marginal:
                    terms = problem.Parser.parse('&'.join(subset))
                    if any(len(term) != 1 for term in terms):
                        raise ValueError("Expected a single response block")
                    rows[frozenset(term[0] for term in terms), child_mass] = None
                else:
                    rows[subset, child_mass] = None
                    remaining = remaining - subset
            if child_mass:
                child = blocks.copy()
                child[block] = (subset, child_mass)
                visit(key, child)

    visit((), initial)
    return [[(1, [name]) for name in sorted(subset)] + [(-value, ['1']), (1, ['=='])]
            for subset, value in rows]

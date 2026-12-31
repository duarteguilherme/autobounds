"""Sparse marginal independence constraints for independent latent roots.

A district need not be a single unrestricted common cause. Response vectors
with disjoint latent parents are independent, including vectors of several
responses. These are necessary restrictions for general latent networks, not
a complete characterization of their latent compatibility inequalities.
"""
from fractions import Fraction


def _known_sums(program, event_cells=None):
    """Extract exact equalities fixing a sum, without using sampling metadata."""
    from .model import Polynomial
    sums = {}
    variables = set(program.parameters)
    for row in program.constraints:
        if not row or row[-1] != ['==']:
            continue
        polynomial = Polynomial.from_tokens(row[:-1], variables)
        terms = [t for t in polynomial.terms if t.variables]
        if not terms or any(len(t.variables) != 1 for t in terms):
            continue
        coefficient = terms[0].coefficient
        if any(t.coefficient != coefficient for t in terms):
            continue
        support = frozenset(t.variables[0] for t in terms)
        sums[support] = -polynomial.constant / coefficient
        if event_cells:
            # A sum of linked events is a cell sum only without duplicates.
            cells = [cell for name in support for cell in event_cells.get(name, (name,))]
            expanded = frozenset(cells)
            if len(expanded) == len(cells):
                sums[expanded] = sums[support]
    return sorted(sums.items(), key=lambda item: (-len(item[0]), sorted(item[0])))


def independent_blocks(dag, nodes):
    """Return maximal pairs of blocks with disjoint latent parents.

    Every maximal right block is the intersection of the independent
    neighborhoods of the left block. Keep distinct nonempty intersections
    as nodes are added, then recover the maximal left block by symmetry.
    """
    parents = {v: dag.find_parents_u(v) for v in sorted(nodes)}
    neighbors = {v: frozenset(w for w in parents if w != v and
                              parents[v].isdisjoint(parents[w]))
                 for v in parents}
    rights = set()
    emitted = set()
    for group in neighbors.values():
        if not group or group in rights:
            continue
        # Yield large blocks immediately so a marginal scope budget can
        # stop the search before enumerating exponentially many partitions.
        new = {group} | {r & group for r in rights if not r.isdisjoint(group)}
        for right in sorted(new - rights, key=sorted):
            left = frozenset.intersection(*(neighbors[v] for v in right))
            pair = tuple(sorted((tuple(sorted(left)), tuple(sorted(right)))))
            if pair not in emitted:
                emitted.add(pair)
                yield pair
        rights.update(new)


def independence_table(names, cells):
    """Index the response cells by the two independent vectors."""
    a_values = sorted({a for a, b in cells})
    b_values = sorted({b for a, b in cells})
    # Normalization implies the omitted last row and column, even at zero.
    left = tuple(tuple(name for b in b_values for name in cells[a, b])
                 for a in a_values[:-1])
    right = tuple(tuple(name for a in a_values for name in cells[a, b])
                  for b in b_values[:-1])
    joint = tuple(tuple(tuple(cells[a, b]) for b in b_values[:-1])
                  for a in a_values[:-1])
    return tuple(names), left, right, joint


def independence_templates(canonical):
    """Index maximal independent response blocks once, before data replay."""
    dag = canonical.dag
    if any(dag.find_parents(u) for u in dag.U):
        raise ValueError('Response independence requires root latent variables.')
    owner = {token: v for v, tokens in canonical.iso_params.items()
             for token in tokens}
    templates = []
    for component in canonical.c_comp:
        partitions = sorted(independent_blocks(dag, component))
        if not partitions:
            continue
        rows = [(name, {owner[t]: t for t in name.split('.')})
                for name in canonical.parameters
                if owner[name.split('.')[0]] in component]
        for left, right in partitions:
            cells = {}
            for name, tokens in rows:
                a = tuple(tokens[v] for v in left)
                b = tuple(tokens[v] for v in right)
                cells.setdefault((a, b), []).append(name)
            templates.append(independence_table((name for name, _ in rows), cells))
    return tuple(templates)


def _fixed_sum(names, known_sums):
    """Certify a marginal by a disjoint cover of observed response events."""
    remaining, value = set(names), Fraction(0)
    for support, fixed in known_sums:
        if support <= remaining:
            remaining.difference_update(support)
            value += fixed
            if not remaining:
                return value
    return None


def _projected_independences(program, component, left, right, known_sums):
    """Expose linear consequences of independence without relaxing the model.

    If A and B are independent response vectors, a known probability p
    of any event E(A) implies P(E(A), B=b) = p P(B=b). Project observed
    supports onto A to propose events, then verify each projected mass
    by disjoint sums. The original type-level products remain in force.
    """
    groups = [frozenset(row) for row in left]
    groups.append(component.difference(*groups))  # omitted normalization category
    candidates = set()
    for support, _ in known_sums:
        if not support <= component:
            continue
        event = frozenset().union(*(group for group in groups if group & support))
        if event and event != component and event not in groups:
            candidates.add(event)
    for event in sorted(candidates, key=lambda s: (len(s), sorted(s))):
        mass = _fixed_sum(event, known_sums)
        if mass is None:
            continue
        for group in right:
            row = [[name] for name in group if name in event]
            row.extend([str(-mass), name] for name in group)
            program.constraints.append(row + [['==']])


def append_independences(program, templates, excluded, *, project=False, event_cells=None):
    """Add marginal definitions and only (r-1)(c-1) product equations.

    Auxiliary marginals prevent expansion of products of large sums. Reuse
    each distinct marginal across partitions; SCIP can fix observed marginals
    during presolve, reducing their product equations to linear constraints.
    """
    used = set(program.parameters)
    marginals = {}
    normalized = set()
    # A removable assumption must never be substituted into a structural row.
    known_sums = (_known_sums(program, event_cells)
                  if templates and not getattr(program, "_preserve_rows", False) else ())

    def active(names):
        return tuple(sorted(n for n in names if n not in excluded))

    def marginal(names):
        names = active(names)
        if not names:
            return None
        # A root marginal is often a disjoint union of observed joint cells.
        # Substitute its exact known sum before introducing any bilinearity.
        value = _fixed_sum(names, known_sums)
        if value is not None:
            return str(value)
        if len(names) == 1:
            return names[0]
        if names not in marginals:
            name = f'_ab_indep_{len(marginals)}'
            while name in used:
                name += '_'
            used.add(name)
            program.parameters.append(name)
            program.constraints.append([[n] for n in names] +
                                       [['-1', name], ['==']])
            marginals[names] = name
        return marginals[names]

    for component, left, right, cells in templates:
        support = active(component)
        if support not in normalized:
            normalization = [[n] for n in support] + [['-1'], ['==']]
            # Normalization is also necessary when no estimand was set yet.
            already_normalized = any(s == frozenset(support) and value == 1
                                     for s, value in known_sums)
            if not already_normalized and normalization not in program.constraints:
                program.constraints.append(normalization)
            normalized.add(support)
        if project:
            for a, b in ((left, right), (right, left)):
                _projected_independences(program, frozenset(support),
                                         [active(s) for s in a],
                                         [active(s) for s in b], known_sums)
        left_names = [marginal(s) for s in left]
        right_names = [marginal(s) for s in right]
        for i, a in enumerate(left_names):
            for j, b in enumerate(right_names):
                if a is None or b is None:
                    continue  # the joint cell is zero as well
                row = [[n] for n in active(cells[i][j])]
                program.constraints.append(row + [['-1', a, b], ['==']])

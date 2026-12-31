"""Compile event probabilities using compatible marginals of response entries."""
from collections import defaultdict
from itertools import combinations, product
from math import prod
from operator import index
from types import SimpleNamespace

import networkx as nx

from .Parser import Parser, clean_irreducible_expr
from .exceptions import UnsupportedModelError


def supports_marginals(dag):
    """Keep full independence templates if a district has disjoint latent parents."""
    return (not any(dag.find_parents(u) for u in dag.U)
            and all(dag.find_parents_u(v) & dag.find_parents_u(w)
                    for group in dag.find_c_components()
                    for v, w in combinations(group, 2)))


class MarginalParser(Parser):
    """One coordinate per evaluated (node, parent configuration).

    A path fixes a partial assignment of coordinates. Within a district its
    probability is one marginal. Different districts contribute a product.
    """

    def __init__(self, dag, number_values, max_parameters):
        self.dag = dag
        self.limit = None if max_parameters is None else index(max_parameters)
        if self.limit is not None and self.limit < 1:
            raise ValueError("max_parameters must be positive or None")
        self.sizes = {v: index(number_values.get(v, 2)) for v in dag.V}
        if any(n < 2 for n in self.sizes.values()):
            raise ValueError("Each variable requires at least two values")
        groups = dag.find_c_components()
        self.owner = {v: i for i, group in enumerate(groups) for v in group}
        self.parents = {v: sorted(dag.find_parents_no_u(v)) for v in dag.V}
        self.nodes = sorted(dag.V)
        self.position = {v: i for i, v in enumerate(self.nodes)}
        self._query_cache = {}
        self.canModel = SimpleNamespace(
            c_comp=groups, number_values=self.sizes, parameters=[])

    def root_name(self, node, value):
        """Encode only observed root levels, even for very large domains."""
        return self._name({(node, ()): int(value)})

    def _name(self, assignment):
        """Make Q terms portable to a fresh parser during data replay."""
        return 'marg_' + '__'.join(
            '_'.join(map(str, (self.position[v], *parents, y)))
            for (v, parents), y in sorted(assignment.items()))

    def _decode(self, name):
        assignment = {}
        for part in name.removeprefix('marg_').split('__'):
            i, *parents, value = map(int, part.split('_'))
            node = self.nodes[i]
            inputs = self.parents[node]
            if (len(inputs) != len(parents) or not 0 <= value < self.sizes[node]
                    or any(not 0 <= y < self.sizes[v] for v, y in zip(inputs, parents))):
                raise ValueError(f"Incompatible response event {name}")
            assignment[node, tuple(parents)] = value
        if len({self.owner[v] for v, _ in assignment}) != 1:
            raise ValueError("A response marginal must belong to one district")
        return assignment

    def _world(self, fixed, observed):
        """Enumerate missing ancestors only, stopping at interventions."""
        pending = set(observed) - fixed.keys()
        needed = set()
        while pending:
            v = pending.pop()
            needed.add(v)
            pending.update(set(self.parents[v]) - fixed.keys() - needed)
        order = [v for v in self.dag.order if v in needed]
        unknown = [v for v in order if v not in observed]
        for values in product(*(range(self.sizes[v]) for v in unknown)):
            state = {**fixed, **observed, **dict(zip(unknown, values))}
            yield {(v, tuple(state[p] for p in self.parents[v])): state[v]
                   for v in order}

    def _parse(self, expr, complete=False):
        if complete:
            raise UnsupportedModelError("Full response paths require full enumeration")
        expr = expr.replace(' ', '')
        if expr.startswith('P('):
            expr = expr[2:-1]
        worlds = defaultdict(dict)
        for part in expr.split('&'):
            (v, y), inputs = clean_irreducible_expr(part)
            fixed = {}
            for node, value in inputs + [[v, y]]:
                if node not in self.sizes or not 0 <= value < self.sizes[node]:
                    raise ValueError(f"Invalid assignment {node}={value}")
            for node, value in inputs:
                if fixed.setdefault(node, value) != value:
                    raise ValueError("Conflicting interventions")
            observed = worlds[tuple(sorted(fixed.items()))]
            if fixed.get(v, y) != y or observed.setdefault(v, y) != y:
                return []
        paths = [{}]
        for inputs, observed in worlds.items():
            # A coordinate shared by several worlds must have the same value.
            paths = [previous | path
                     for path in self._world(dict(inputs), observed)
                     for previous in paths
                     if all(previous.get(k, y) == y for k, y in path.items())]
        terms = []
        for path in paths:
            groups = defaultdict(dict)
            for key, y in path.items():
                groups[self.owner[key[0]]][key] = y
            terms.append(tuple(self._name(groups[i]) for i in sorted(groups)) or ('1',))
        return terms

    def is_active(self, *args, **kwargs):
        raise UnsupportedModelError("Named strata require full enumeration")

    def append_tables(self, program):
        """Build tables only for events still referenced at compilation."""
        factors = {factor for row in program.constraints for term in row
                   for factor in term}
        events = {name: self._decode(name) for name in factors
                  if name.startswith('marg_')}
        used = sorted(events)
        graph = nx.Graph()
        for name in used:
            scope = sorted(events[name])
            # A single event already requires all these entries in one bag.
            if self.limit is not None and (len(scope) >= self.limit.bit_length()
                                           or prod(self.sizes[v] for v, _ in scope) > self.limit):
                raise ValueError(f"Response scope exceeds max_parameters={self.limit}")
            graph.add_nodes_from(scope)
            graph.add_edges_from(combinations(scope, 2))
        if not graph:
            return
        # Each event scope is a clique. Fill-in ensures even cyclic scopes
        # are contained in bags of a tree with the running intersection property.
        _, tree = nx.approximation.treewidth_min_fill_in(graph)
        count = len(used) + sum(prod(self.sizes[v] for v, _ in bag) for bag in tree)
        if self.limit is not None and count > self.limit:
            raise ValueError(f"Marginal tables require {count} parameters, "
                             f"exceeding max_parameters={self.limit}")
        if set(program.parameters).intersection(used):
            raise ValueError("Parameter name conflicts with a response marginal")
        program.parameters.extend(used)
        reserved = set(program.parameters)
        tables = {}
        owner = defaultdict(set)
        for i, bag in enumerate(tree):
            keys = sorted(bag)
            for key in keys:
                owner[key].add(i)
            cells = {}
            for j, values in enumerate(product(*(range(self.sizes[v]) for v, _ in keys))):
                name = f'cell_{i}_{j}'
                if name in reserved:
                    raise ValueError(f"Reserved response cell name {name}")
                cells[name] = dict(zip(keys, values))
            program.parameters.extend(cells)
            tables[bag] = cells
            program.constraints.append([[name] for name in cells] + [['-1'], ['==']])

        # Glue adjacent laws on their entire separator. A global law exists
        # by sampling each child conditional on the separator. Zero-mass
        # separators are never visited, so positivity is unnecessary.
        for left, right in tree.edges:
            shared = sorted(left & right)
            if not shared:
                continue
            sums = defaultdict(list)
            for bag, sign in ((left, []), (right, ['-1'])):
                for name, cell in tables[bag].items():
                    sums[tuple(cell[k] for k in shared)].append(sign + [name])
            program.constraints.extend(row + [['==']] for row in sums.values())
        bags = list(tree)
        for name in used:
            event = events[name]
            candidates = set.intersection(*(owner[key] for key in event))
            bag = min((bags[i] for i in sorted(candidates)), key=lambda b: len(tables[b]))
            matches = [[cell] for cell, values in tables[bag].items()
                       if all(values[key] == y for key, y in event.items())]
            program.constraints.append(matches + [['-1', name], ['==']])

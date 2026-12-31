"""Compile event probabilities using compatible marginals of response entries."""
from collections import defaultdict
from itertools import combinations, product
from math import prod
from operator import index
from types import SimpleNamespace

import networkx as nx

from .Parser import Parser, clean_irreducible_expr
from .exceptions import UnsupportedModelError
from .response_independence import (
    append_independences, independence_table, independent_blocks,
)


def supports_marginals(dag):
    """Response independence assumes latent roots."""
    return not any(dag.find_parents(u) for u in dag.U)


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

    def _layout(self, tree, events, reuse_cells):
        """Count variables, equalities and their terms before allocating cells."""
        sizes = {bag: prod(self.sizes[v] for v, _ in bag) for bag in tree}
        owner = defaultdict(set)
        bags = list(tree)
        for i, bag in enumerate(bags):
            for key in bag:
                owner[key].add(i)

        cells = sum(sizes.values())
        rows = len(tree)
        terms = cells + rows  # one normalization constant per table
        for left, right in tree.edges:
            shared = left & right
            if shared:
                rows += prod(self.sizes[v] for v, _ in shared)
                terms += sizes[left] + sizes[right]

        aliases = defaultdict(dict)
        links = {}
        for name, event in events.items():
            candidates = set.intersection(*(owner[key] for key in event))
            bag = bags[min(candidates, key=lambda i: (sizes[bags[i]], i))]
            if reuse_cells and len(bag) == len(event):
                # An event fixing every coordinate is already a table cell.
                aliases[bag][tuple(event[k] for k in sorted(bag))] = name
            else:
                links[name] = bag
                rows += 1
                terms += 1 + sizes[bag] // prod(self.sizes[v] for v, _ in event)
        parameters = cells + len(links)
        return SimpleNamespace(tree=tree, aliases=aliases, links=links, cells=cells,
                               parameters=parameters, rows=rows, terms=terms,
                               cost=parameters + rows + terms)

    def _plans(self, graph, events, automatic):
        """Compare a single joint table with a junction tree on each component.

        Disconnected scopes have disjoint coordinates, so their laws can
        always be extended by a product within the same district. No extra
        independence is imposed on any event in the program.
        """
        if not automatic:
            _, tree = nx.approximation.treewidth_min_fill_in(graph)
            return [self._layout(tree, events, False)]

        components = list(nx.connected_components(graph))
        component_of = {key: i for i, group in enumerate(components) for key in group}
        grouped = [dict() for _ in components]
        for name, event in events.items():
            grouped[component_of[next(iter(event))]][name] = event
        alternatives = []
        for group, local in zip(components, grouped):
            _, tree = nx.approximation.treewidth_min_fill_in(graph.subgraph(group))
            split = self._layout(tree, local, True)
            choices = [split]
            # A joint table costs at least two units per cell (one variable
            # and one normalization term). Skip it if it cannot win on
            # either cost or parameter budget. Never build the product here.
            cap = max(split.cost // 2, split.parameters)
            if len(tree) > 1 and len(group) < cap.bit_length():
                count = prod(self.sizes[v] for v, _ in group)
                if count <= cap:
                    joint = nx.Graph()
                    joint.add_node(frozenset(group))
                    choices.append(self._layout(joint, local, True))
            alternatives.append(choices)

        plans = [min(choices, key=lambda p: (p.cost, p.parameters))
                 for choices in alternatives]
        if self.limit is not None and sum(p.parameters for p in plans) > self.limit:
            plans = [min(choices, key=lambda p: (p.parameters, p.cost))
                     for choices in alternatives]
        return plans

    def _add_scope(self, graph, scope):
        if self.limit is not None and (
            len(scope) >= self.limit.bit_length()
            or prod(self.sizes[v] for v, _ in scope) > self.limit
        ):
            raise ValueError(f"Response scope exceeds max_parameters={self.limit}")
        graph.add_nodes_from(scope)
        graph.add_edges_from(combinations(scope, 2))

    def _scope_graph(self, events):
        """Cover each independent pair of response vectors in a single bag.

        Project onto all used entries in each connected event component.
        Multiplying the component laws and fixing unused entries to constants
        extends these projected independences to the complete vectors.
        """
        graph = nx.Graph()
        for event in events.values():
            self._add_scope(graph, sorted(event))
        blocks = []
        for group in list(nx.connected_components(graph)):
            nodes = {v for v, _ in group}
            for left, right in independent_blocks(self.dag, nodes):
                a = sorted(k for k in group if k[0] in left)
                b = sorted(k for k in group if k[0] in right)
                self._add_scope(graph, a + b)
                blocks.append((a, b))
        return graph, blocks

    def append_tables(self, program, *, automatic=False, project=False):
        """Plan and materialize only events still referenced at compilation."""
        factors = {factor for row in program.constraints for term in row
                   for factor in term}
        events = {name: self._decode(name) for name in sorted(factors)
                  if name.startswith('marg_')}
        graph, blocks = self._scope_graph(events)
        plans = self._plans(graph, events, automatic) if graph else []
        count = sum(p.parameters for p in plans)
        if self.limit is not None and count > self.limit:
            raise ValueError(f"Marginal tables require {count} parameters, "
                             f"exceeding max_parameters={self.limit}")
        reserved = set(program.parameters)
        if reserved.intersection(events):
            raise ValueError("Parameter name conflicts with a response marginal")
        reserved.update(events)
        offset = 0
        templates = []
        event_cells = {} if blocks else None
        for plan in plans:
            tables = self._emit(program, plan, events, reserved, offset, event_cells)
            offset += len(plan.tree)
            for left, right in blocks:
                scope = set(left + right)
                candidates = [bag for bag in tables if scope <= bag]
                if not candidates:
                    continue  # a different connected component
                table = tables[min(candidates, key=lambda bag: len(tables[bag]))]
                cells = defaultdict(list)
                for name, values in table.items():
                    a = tuple(values[k] for k in left)
                    b = tuple(values[k] for k in right)
                    cells[a, b].append(name)
                templates.append(independence_table(table, cells))
        if len(templates) != len(blocks):
            raise RuntimeError("Missing response independence table")
        before = len(program.parameters)
        start = len(program.constraints)
        if templates:
            append_independences(program, templates, set(), project=project,
                                 event_cells=event_cells)
            count += len(program.parameters) - before
            if self.limit is not None and count > self.limit:
                raise ValueError(f"Marginal tables and independence constraints "
                                 f"require {count} parameters, exceeding max_parameters={self.limit}")
        extra = program.constraints[start:]
        return {"formulation": "marginal", "parameters": count, "tables": offset,
                "cells": sum(p.cells for p in plans),
                "equations": sum(p.rows for p in plans) + len(extra),
                "terms": sum(p.terms for p in plans) + sum(len(r) - 1 for r in extra)}

    def _emit(self, program, plan, events, reserved, offset, event_cells):
        """Materialize the selected tables and their overlap equations once."""
        tree = plan.tree
        program.parameters.extend(plan.links)
        tables = {}
        for i, bag in enumerate(tree, offset):
            keys = sorted(bag)
            cells = {}
            aliases = plan.aliases[bag]
            for j, values in enumerate(product(*(range(self.sizes[v]) for v, _ in keys))):
                name = aliases.get(values)
                if name is None:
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
        for name, bag in plan.links.items():
            event = events[name]
            matches = [[cell] for cell, values in tables[bag].items()
                       if all(values[key] == y for key, y in event.items())]
            if event_cells is not None:
                event_cells[name] = tuple(row[0] for row in matches)
            program.constraints.append(matches + [['-1', name], ['==']])
        return tables

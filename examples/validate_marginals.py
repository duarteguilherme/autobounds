"""Reproducible differential checks of full and marginal response programs.

Run python -m examples.validate_marginals --cases 3000 --jobs 4
Every case has a separate seed. Replay one with --start SEED --cases 1.
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from fractions import Fraction
from itertools import product
import json
from math import isfinite
from random import Random
from traceback import format_exc

import pandas as pd

from autobounds import Bounder, DAG, Query
from autobounds.backends.scip import ScipBackend
from autobounds.model import Polynomial, Term

TOL = 1e-6


def design(rng, overlap=False):
    """Generate a small DAG and either disjoint or overlapping latent groups."""
    while True:
        nodes = 'ABCD'[:rng.choice([2, 3, 3, 4])]
        if overlap and len(nodes) < 3:
            continue
        sizes = dict.fromkeys(nodes, 2)
        if rng.random() < .55:
            sizes[rng.choice(nodes)] = rng.choice([3, 3, 4, 5])
        parents = {'A': []}
        for i, node in enumerate(nodes[1:], 1):
            parents[node] = [p for p in nodes[:i] if rng.random() < .4]
            if not parents[node]:
                parents[node] = [rng.choice(nodes[:i])]
        groups = []
        for v in nodes:
            if groups and rng.random() < .5:
                rng.choice(groups).append(v)
            else:
                groups.append([v])
        if overlap:
            groups = [[a, b] for a, b in zip(nodes, nodes[1:])]
        edges = [f'{p} -> {v}' for v in nodes for p in parents[v]]
        latent = []
        for group in groups:
            if len(group) > 1:
                u = 'U' + group[0]
                latent.append(u)
                edges.extend(f'{u} -> {v}' for v in group)
        graph = DAG(', '.join(edges), unob=','.join(latent))
        if graph.complexity(sizes)['total_parameters'] <= 256:
            return graph, sizes, parents, groups


def population(rng, sizes, parents, groups, sparse, overlap=False):
    """Enumerate independent draws of finite latent variables.

    Each state specifies deterministic potential responses at every input.
    Modular shifts over the full product give positive observational support.
    For sparse tables remove states and fix the natural treatment at zero.
    """
    if overlap:
        # Draw independent noises. Each response uses its own noise and
        # the previous node's noise, giving a chain of shared latent roots.
        groups = [[v] for v in sizes]
    blocks = []
    for group in groups:
        base = {}
        for v in group:
            inputs = product(*(range(sizes[p]) for p in parents[v]))
            base[v] = {key: rng.randrange(sizes[v]) for key in inputs}
        states = []
        shifts = list(product(*(range(sizes[v]) for v in group)))
        if sparse:
            shifts = rng.sample(shifts, rng.randint(1, len(shifts)))
        for shift in shifts:
            functions = {}
            for v, offset in zip(group, shift):
                functions[v] = {
                    key: 0 if sparse and v == 'A' else (value + offset) % sizes[v]
                    for key, value in base[v].items()
                }
            states.extend([functions] * rng.randint(1, 3))
        blocks.append(states)

    def evaluate(functions, intervention):
        state = {}
        for v in sizes:
            key = tuple(state[p] for p in parents[v])
            state[v] = intervention.get(v, functions[v][key])
        return state

    # Repeated states represent integer frequency weights.
    for draw in product(*blocks):
        functions = {v: f for block in draw for v, f in block.items()}
        if overlap:
            noise = [next(iter(functions[v].values())) for v in sizes]
            for i, v in enumerate(sizes):
                if i:
                    functions[v] = {k: (y + noise[i-1]) % sizes[v]
                                    for k, y in functions[v].items()}
        yield (functions, evaluate(functions, {}),
               [evaluate(functions, {'A': a}) for a in range(sizes['A'])])


def check_witness(problem, program, model, draws, truth):
    """Evaluate each emitted constraint exactly at the known generating law."""
    weights = Counter()
    if problem.response_formulation == 'full':
        for functions, _, _ in draws:
            for group in problem.dag.find_c_components():
                tokens = [v + ''.join(map(str, functions[v].values())) for v in sorted(group)]
                weights['.'.join(tokens)] += 1
    else:
        events = {name: problem.Parser._decode(name) for name in sorted(program.parameters)
                  if name.startswith('marg_')}
        graph, _ = problem.Parser._scope_graph(events)
        plans = problem.Parser._plans(graph, events, problem._auto_response) if graph else []
        bags = [sorted(bag) for plan in plans for bag in plan.tree]
        for functions, _, _ in draws:
            for name, event in events.items():
                if all(functions[v][key] == y for (v, key), y in event.items()):
                    weights[name] += 1
            for i, bag in enumerate(bags):
                j = 0
                for v, key in bag:
                    j = j * problem.number_values[v] + functions[v][key]
                weights[f'cell_{i}_{j}'] += 1
    values = {v.name: Fraction(weights[v.name], len(draws))
              for v in model.variables + model.zero_variables}
    for row in program.constraints:
        if len(row) > 2 and len(row[-2]) == 2 and row[-2][0] == '-1':
            target = row[-2][1]
            if target.startswith('_ab_indep_'):
                values[target] = sum(values[t[0]] for t in row[:-2])
    values['objvar'] = truth
    for var in model.zero_variables:
        if values[var.name]:
            raise AssertionError(f'Positive mass eliminated for {var.name}')
    for row in model.constraints:
        value = row.expression.evaluate(values)
        if not {'==': value == 0, '<=': value <= 0, '>=': value >= 0}[row.relation]:
            raise AssertionError(f'{problem.response_formulation}: {value} {row.relation} 0')


def check_events(graph, sizes, parents, expressions):
    """Expand marginal factors back to full types, comparing every monomial."""
    full = Bounder(graph, sizes, response_formulation='full')
    reduced = Bounder(graph, sizes, response_formulation='marginal')
    if reduced.response_formulation != 'marginal':
        raise AssertionError('Unexpected fallback')
    # Index full types by individual responses with canonical parent order.
    index = {}
    for _, name in full.parameters:
        for token in name.split('.'):
            v = token[0]  # Generated node names are single letters.
            inputs = product(*(range(sizes[p]) for p in parents[v]))
            for key, y in zip(inputs, token[1:], strict=True):
                index.setdefault((v, key, int(y)), set()).add(name)
    expansions = {}
    for expr in expressions:
        expanded = Counter()
        for term in reduced.Parser.parse(expr):
            for name in term:
                if name not in expansions:
                    event = reduced.Parser._decode(name)
                    expansions[name] = set.intersection(
                        *(index[v, key, y] for (v, key), y in event.items()))
            for monomial in product(*(expansions[name] for name in term)):
                expanded[tuple(sorted(monomial))] += 1
        expected = Counter(tuple(sorted(term)) for term in full.Parser.parse(expr))
        if expected != expanded:
            raise AssertionError(f'Event polynomial differs for {expr}')


def generate(seed, overlap=False):
    rng = Random(seed)
    graph, sizes, parents, groups = design(rng, overlap)
    sparse = rng.random() < .35
    draws = list(population(rng, sizes, parents, groups, sparse, overlap))
    pop = [(obs, worlds) for _, obs, worlds in draws]
    counts = Counter(tuple(obs.values()) for obs, _ in pop)
    cells = product(*(range(n) for n in sizes.values()))
    data = pd.DataFrame([(*key, Fraction(counts[key], len(pop))) for key in cells],
                        columns=[*sizes, 'prob'])
    a, b = rng.sample(range(sizes['A']), 2)
    v, w = rng.choices(list(sizes)[1:], k=2)
    y, z = rng.randrange(sizes[v]), rng.randrange(sizes[w])
    first = f'{v}(A={a})={y}'
    second = f'{w}(A={b})={z}'
    both = first + '&' + second
    x = rng.choice(pop)[0]['A']
    cond = f'A={x}'
    flags = [(worlds[a][v] == y, worlds[b][w] == z, obs['A'] == x)
             for obs, worlds in pop]
    joint = Fraction(sum(i and j for i, j, _ in flags), len(pop))
    contrast = Fraction(sum(i - j for i, j, _ in flags), len(pop))
    conditional = Fraction(sum(i and k for i, _, k in flags), sum(k for _, _, k in flags))
    query = rng.choice(['joint', 'contrast', 'conditional', 'weighted'])
    truth = dict(joint=joint, contrast=contrast, conditional=conditional,
                 weighted=2 * joint - contrast)[query]
    restriction = rng.choice(['none', 'upper', 'lower', 'equality', 'exclusion'])
    # Exclusions are feasible only when the generating model assigns zero.
    if restriction == 'exclusion' and joint:
        restriction = 'upper'
    conflict = rng.choice(['none'] * 4 + ['observed', 'partition'])
    formulation = rng.choice(['auto', 'auto', 'joint', 'rectangular'])

    expressions = {first, second, both, cond, first + '&' + cond}
    expressions.update(f'{v}(A={a})={level}' for level in range(sizes[v]))
    for cell in data[list(sizes)].itertuples(index=False, name=None):
        expressions.add('&'.join(f'{node}={level}' for node, level in zip(sizes, cell)))
    check_events(graph, sizes, parents, sorted(expressions))

    def build(mode, *, retry=False):
        problem = Bounder(graph, sizes, response_formulation=mode)
        if mode != "auto" and problem.response_formulation != mode:
            raise AssertionError('Unexpected fallback')
        problem.load_data(data, formulation="auto" if retry else formulation)
        cross = problem.p(both)
        effect = problem.p(first) - problem.p(second)
        if restriction == 'upper':
            problem.add_assumption(cross, '<=', joint)
        elif restriction == 'lower':
            problem.add_assumption(effect, '>=', contrast)
        elif restriction == 'equality':
            problem.add_assumption(effect, '==', contrast)
        elif restriction == 'exclusion':
            problem.set_p_to_zero(cross)
        if conflict == 'observed':
            problem.set_p_to_zero(problem.p(cond))
        elif conflict == 'partition':
            # Every potential response to a fixed intervention must take a value.
            for level in range(sizes[v]):
                problem.set_p_to_zero(problem.p(f'{v}(A={a})={level}'))
        if query == 'conditional':
            target = problem.p(first, cond=cond)
        elif query == 'weighted':
            target = cross + cross - effect
        else:
            target = cross if query == 'joint' else effect
        problem.set_estimand(target)
        # All objectives lie in [-1, 3], including conditional probabilities.
        if retry and query == 'conditional':
            # The conditioning probability is observed and strictly positive.
            mass = Fraction(sum(k for _, _, k in flags), len(flags))
            problem.add_assumption(problem.p(first + '&' + cond) - Query('objvar') * mass)
        program = problem.write_program()
        model = program.compile(limits=(-1, 3))
        if conflict == 'none':
            check_witness(problem, program, model, draws, truth)
        return model

    info = dict(seed=seed, checked_events=len(expressions), nodes=len(sizes), sizes=sizes,
                parents=parents, groups=groups,
                sparse=sparse, query=query, events=[first, second, cond], conflict=conflict,
                restriction=restriction, formulation=formulation, truth=float(truth))
    return info, build


def endpoint(model, sense, seconds):
    solver = ScipBackend.build_model(model, sense)
    solver.hideOutput()
    solver.setParam('limits/time', seconds)
    solver.setParam('numerics/feastol', 1e-7)
    solver.optimize()
    status = str(solver.getStatus())
    result = {'status': status}
    if status == 'optimal':
        result.update(primal=solver.getPrimalbound(), dual=solver.getDualbound())
    return result


def classify(info, results):
    """Require every certificate and consistency with the generating SCM."""
    expected = 'optimal' if info['conflict'] == 'none' else 'infeasible'
    statuses = {end['status'] for pair in results.values() for end in pair}
    if 'solver_error' in statuses:
        return 'solver_error'
    if statuses - {expected, 'timelimit'}:
        return 'status_mismatch'
    if 'timelimit' in statuses:
        return 'timeout'
    if expected == 'infeasible':
        return expected
    for direction in range(2):
        values = [pair[direction][key] for pair in results.values()
                  for key in ('primal', 'dual')]
        if not all(map(isfinite, values)) or max(values) - min(values) > TOL:
            return 'bound_mismatch'
        if direction == 0 and max(values) > info['truth'] + TOL:
            return 'witness_excluded'
        if direction == 1 and min(values) < info['truth'] - TOL:
            return 'witness_excluded'
    return 'optimal'


def substitute_linear_rows(model):
    """Keep linear constraints and use their exact equalities inside products.

    Diagnostic retry only. The original domains, linear rows and objective
    remain in the model. Every substitution is justified by a retained row.
    """
    pivots = {}

    def expand(poly):
        terms = Counter({t.variables: t.coefficient for t in poly.terms})
        for name, rhs in pivots.items():
            for key in list(terms):
                if name not in key or key not in terms:
                    continue
                rest = list(key)
                rest.remove(name)
                scale = terms.pop(key)
                for new, coef in rhs.items():
                    k = tuple(sorted(tuple(rest) + new))
                    terms[k] += scale * coef
                    if not terms[k]:
                        del terms[k]
        return terms

    for row in model.constraints:
        if row.relation != '==' or row.expression.degree != 1:
            continue
        terms = expand(row.expression)
        pivot = next((k for k in terms if k and k != ('objvar',)), None)
        if pivot:
            scale = -terms.pop(pivot)
            pivots[pivot[0]] = {k: c / scale for k, c in terms.items()}
    rows = []
    for row in model.constraints:
        if row.expression.degree > 1:
            terms = expand(row.expression)
            expression = Polynomial(tuple(Term(c, k) for k, c in terms.items()))
            row = replace(row, expression=expression)
        rows.append(row)
    return replace(model, constraints=tuple(rows))


def compare(info, models, seconds, previous=None):
    """Keep both independent solves. Never infer one endpoint from the other."""
    results = {}
    for mode, model in models.items():
        if previous and all(e['status'] == 'optimal' for e in previous[mode]):
            results[mode] = previous[mode]
            continue
        pair = results[mode] = []
        for sense in ('minimize', 'maximize'):
            try:
                pair.append(endpoint(model, sense, seconds))
            except Exception as exc:
                pair.append({'status': 'solver_error', 'detail': str(exc)})
    return dict(results=results, status=classify(info, results), seconds=seconds)


def validate(args):
    seed, seconds, retry_seconds, *options = args
    info = {'seed': seed}
    try:
        info, build = generate(seed, overlap=len(options) > 1 and options[1])
        modes = ('full', 'marginal')
        if options and options[0]:
            modes += ('auto',)
        models = {mode: build(mode) for mode in modes}
        info['witness_checked'] = info['conflict'] == 'none'
        first = info['direct'] = compare(info, models, seconds)
        info['status'] = first['status']
        if retry_seconds and info['status'] not in ('optimal', 'infeasible'):
            models = {mode: build(mode, retry=True) for mode in modes}
            retry = info['automatic'] = compare(info, models, seconds)
            info['status'] = retry['status']
            if info['status'] == 'timeout':
                simplified = {k: substitute_linear_rows(m) for k, m in models.items()}
                last = compare(info, simplified, retry_seconds, retry['results'])
                info['substitution'] = last
                info['status'] = last['status']
    except Exception:
        info.update(status='error', error=format_exc())
    return info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--overlap', action='store_true',
                        help='generate chains of overlapping latent roots')
    parser.add_argument('--include-auto', action='store_true',
                        help='also compare the automatically selected response tables')
    parser.add_argument('--start', type=int, default=0)
    parser.add_argument('--cases', type=int, default=3000)
    parser.add_argument('--jobs', type=int, default=1)
    parser.add_argument('--seconds', type=float, default=.4, help='SCIP seconds per endpoint')
    parser.add_argument('--retry-seconds', type=float, default=0,
                        help='enable diagnostic retries with this final endpoint time limit')
    parser.add_argument('--output', default='marginal-validation.jsonl')
    args = parser.parse_args()
    if (min(args.cases, args.jobs, args.seconds) <= 0 or not isfinite(args.seconds)
            or args.retry_seconds < 0 or not isfinite(args.retry_seconds)):
        parser.error('Use positive cases, jobs and finite seconds. Retry seconds may be zero.')
    tasks = ((i, args.seconds, args.retry_seconds, args.include_auto, args.overlap)
             for i in range(args.start, args.start + args.cases))
    direct, final = Counter(), Counter()
    with open(args.output, 'w') as log, ProcessPoolExecutor(args.jobs) as pool:
        for row in pool.map(validate, tasks, chunksize=3):
            print(json.dumps(row), file=log, flush=True)
            direct[row.get('direct', {}).get('status', 'error')] += 1
            final[row['status']] += 1
    print('Direct', dict(direct))
    if args.retry_seconds:
        print('After diagnostic retries', dict(final))
    # A successful diagnostic rerun must not turn a direct failure into a pass.
    if (set(direct) | set(final)) - {'optimal', 'infeasible'}:
        raise SystemExit(1)


if __name__ == '__main__':
    main()

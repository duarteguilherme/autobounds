"""Compare response bounds to adjustment, front-door and napkin formulas.

Run from the repository root after installing Autobounds. The synthetic
population tables are exact. The two hidden variables in the napkin example
are independent, so X(z) is independent of Y(x) even though both depend
statistically on W. Replacing them by a single latent changes the model.
"""
from fractions import Fraction
from itertools import product

import pandas as pd

from autobounds import Bounder, DAG


def bernoulli(bit, tenths):
    return Fraction(tenths if bit else 10 - tenths, 10)


def adjustment():
    dag = DAG("W -> X, W -> Y, X -> Y")

    def law(w, x, y):
        return (bernoulli(w, 5) * bernoulli(x, 2 + 6*w)
                * bernoulli(y, 1 + 4*w + 2*x))

    def risk(x):
        return sum(sum(law(w, t, y) for t, y in product(range(2), repeat=2))
                   * law(w, x, 1) / sum(law(w, x, y) for y in range(2))
                   for w in range(2))

    return dag, "WXY", law, risk


def front_door():
    dag = DAG("X -> M, M -> Y, U -> X, U -> Y", unob="U")

    def law(x, m, y):
        return (bernoulli(x, 4) * bernoulli(m, 2 + 6*x)
                * bernoulli(y, 1 + 4*m + 2*x))

    def joint(x, m):
        return sum(law(x, m, y) for y in range(2))

    def marginal(x):
        return sum(joint(x, m) for m in range(2))

    def risk(x):
        # Average the outcome over natural treatment, then over M under x.
        return sum(joint(x, m) / marginal(x) * marginal(t)
                   * law(t, m, 1) / joint(t, m)
                   for m, t in product(range(2), repeat=2))

    return dag, "XMY", law, risk


def napkin():
    dag = DAG("W -> Z, Z -> X, X -> Y, U -> W, U -> X, V -> W, V -> Y",
              unob="U,V")

    def law(w, z, x, y):
        return sum(bernoulli(w, 1 + 3*u + 4*v) * bernoulli(z, 2 + 6*w)
                   * bernoulli(x, 1 + 4*z + 3*u) * bernoulli(y, 1 + 3*x + 4*v)
                   / 4 for u, v in product(range(2), repeat=2))

    def fixed_z(z, x, y):
        # P(x,y | do(z)) = sum_w P(w) P(x,y | w,z).
        total = 0
        for w in range(2):
            pw = sum(law(w, *cell) for cell in product(range(2), repeat=3))
            pwz = sum(law(w, z, i, j) for i, j in product(range(2), repeat=2))
            total += pw * law(w, z, x, y) / pwz
        return total

    def risk(x):
        risks = [fixed_z(z, x, 1) / sum(fixed_z(z, x, y) for y in range(2))
                 for z in range(2)]
        assert risks[0] == risks[1]
        return risks[0]

    return dag, "WZXY", law, risk


def fixture(design):
    dag, names, law, risk = design()
    data = pd.DataFrame(
        [(*cell, law(*cell)) for cell in product(range(2), repeat=len(names))],
        columns=[*names, "prob"],
    )
    return dag, data, risk(1) - risk(0)


if __name__ == "__main__":
    for design in (adjustment, front_door, napkin):
        graph, table, reference = fixture(design)
        assert graph.is_rectangular(table.columns.drop("prob"))
        problem = Bounder(graph)
        problem.load_data(table, formulation="rectangular")
        problem.set_ate("X", "Y")
        program = problem.write_program()
        reduced = program.linearize().model
        assert reduced.objective.degree == 0
        assert reduced.objective.constant == reference
        # Still solve the original problem to check numerical feasibility.
        bounds = program.run_scip(verbose=False, maxtime=15, theta=-1)
        print(design.__name__, "formula", reference, "SCIP", bounds[:2])
        for endpoint in bounds[:2]:
            for key in ("primal", "dual"):
                assert abs(endpoint[key] - float(reference)) < 1e-6

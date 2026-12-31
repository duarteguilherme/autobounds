"""Compare reduced memo calculations to public projection and independent LPs."""
from itertools import product

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("clarabel")
pytest.importorskip("scipy")
from scipy.optimize import linprog
from scipy.stats import chi2

from examples.ci_memo_check import DESIGNS, RADII, projections
from examples.ci_memo_grid import compare, grid
from examples.ci_stress_test import iv_model
from examples.ci_boundary import A, X0, X1, clopper_pearson


def test_table_one_against_compiled_program(monkeypatch):
    x = np.random.default_rng([20261231, 2, 1000, 0, 0]).multinomial(
        1000, np.ravel(DESIGNS[2][2])/2)
    np.testing.assert_array_equal(x, [441, 49, 6, 21, 36, 13, 49, 385])
    raw = pd.DataFrame(np.repeat(list(product(range(2), repeat=3)), x, axis=0),
                       columns=list("ZDY"))
    problem = iv_model(raw, False)
    cp, gr, wilks = projections("em", x)
    np.testing.assert_allclose(gr, [.5037, .8921], atol=.00005)
    for method, expected in [("cp", cp), ("kl", wilks), ("kl", gr)]:
        if expected is gr:
            monkeypatch.setattr(chi2, "isf", lambda alpha, df: 2*RADII[1000])
        r = problem.solve(ci=True, ci_method="projection", projection_method=method,
                          verbose_result=False)
        for field in ("primal", "dual"):
            np.testing.assert_allclose([r[s][field] for s in ("lower", "upper")],
                                       expected, atol=1e-6)


@pytest.mark.filterwarnings("ignore:Unrecognized options.*")
@pytest.mark.parametrize("kind", ["iv", "em"])
def test_grid_against_distinct_solvers(kind):
    x = grid(True)[:100]
    decisions = compare(x, kind)
    keep = X0 <= X1 if kind == "em" else np.ones(16, dtype=bool)
    for row, counts in zip(decisions.itertuples(), x):
        maps = A.reshape(2, 2, 2, 16)[:, :, :, keep]
        mat = []
        for z, cells in enumerate(counts.reshape(2, 2, 2)):
            pairs = [(cells.sum(1), maps[z].sum(1))]
            pairs.extend(zip(cells, maps[z]))
            for pair, design in pairs:
                lo, hi = clopper_pearson(pair[1], pair.sum(), 7)
                mat.extend([lo*design.sum(0)-design[1], design[1]-hi*design.sum(0)])
        lp = linprog(np.zeros(sum(keep)), mat, np.zeros(len(mat)),
                     np.ones((1, sum(keep))), [1], method="highs", options={"threads": 1})
        assert lp.status in (0, 2)
        assert lp.success == (row.CP == "Solved")
        # The conic projection has finite bounds precisely for a nonempty region.
        assert np.isfinite(projections(kind, counts)[1]).all() != row.GR_reject

"""Coverage checks using known binary formulas and the production delta calibration."""
from itertools import product

import numpy as np

from autobounds.workflows.directional import _intervals


def ratio(counts):
    # Within the treated arm, risk is p11 / (p10+p11).
    p = counts / counts.sum()
    d = p[2] + p[3]
    risk = p[3] / d
    row = [risk, 0., 0., -risk/d, (1-risk)/d]
    return dict(counts=[counts.tolist()], family="fractional", lower=[row], upper=[row])


def corners(successes, n, xor):
    # On the open region m0 < m1, m0+m1 < 1 and y0 < y1, y0+y1 < 1,
    # the two positive response intervals are [m1-m0,m1] and [y1-y0,y1].
    p = successes/n
    rows = []
    for i, j in product((0, 1), repeat=2):
        da, db = np.array([-i, 1, 0, 0]), np.array([0, 0, -j, 1])
        a, b = da @ p, db @ p
        value = a+b-2*a*b if xor else a*b
        grad = (1-2*b)*da + (1-2*a)*db if xor else b*da+a*db
        rows.append([value-grad @ p, *np.column_stack((np.zeros(4), grad)).ravel()])
    return dict(counts=[[n-int(k), int(k)] for k in successes], family="multilinear",
                vertices=True, lower=rows, upper=rows)


def tied_minimum_interval(envelope, draws, rng):
    """For comparison only, the plug-in derivative treats near ties as exact."""
    from autobounds.workflows.directional import _select
    tables = envelope["counts"]
    kappa = np.sqrt(np.log(min(map(sum, tables))))
    rows = np.asarray(envelope["lower"])
    low, left = _select(-rows, tables, kappa)
    high, right = _select(rows, tables, kappa)
    noise = rng.standard_normal((draws, left.shape[1]))
    q = [max(0., np.quantile(-(noise @ g.T).max(axis=1), .975, method="higher"))
         for g in (left, right)]
    return -low-q[0], high+q[1]


def run(reps=2000, draws=1999):
    rng = np.random.default_rng(653)
    n = 4000
    for label, p, truth in [
        ("conditional risk", [.3, .2, .25, .25], (.5, .5)),
        ("product", [.1, .7, .15, .6], (.27, .42)),
        ("exact tie", [.2, .6, .2, .6], (.48, .52)),
        ("near tie", [.2, .61, .2, .6], (.478, .522)),
    ]:
        covered = naive = 0
        for i in range(reps):
            if label == "conditional risk":
                envelope = ratio(rng.multinomial(n, p))
            else:
                k = rng.binomial(n, p)
                assert all(0 < a < b and a+b < n for a, b in k.reshape(2, 2))
                envelope = corners(k, n, label != "product")
            result = _intervals(envelope, draws, rng, None)
            if envelope.get("vertices"):
                lo, hi = tied_minimum_interval(envelope, draws, rng)
                naive += lo <= truth[0] and hi >= truth[1]
            covered += (result["2.5% lb bounds"] <= truth[0]
                        and result["97.5% ub bounds"] >= truth[1])
        print(label, f"{covered}/{reps}", f"{covered/reps:.2%}",
              f"plug-in minimum {naive/reps:.2%}" if label != "conditional risk" else "",
              flush=True)


if __name__ == "__main__":
    run()

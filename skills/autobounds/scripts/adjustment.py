"""An exact population risk difference standardized over a binary common cause."""
from fractions import Fraction

import pandas as pd
from autobounds import DAG, identify_ate


def main():
    graph = DAG("W -> X, W -> Y, X -> Y")
    table = pd.DataFrame({
        "W": [0, 0, 0, 0, 1, 1, 1, 1],
        "X": [0, 0, 1, 1, 0, 0, 1, 1],
        "Y": [0, 1, 0, 1, 0, 1, 0, 1],
        "prob": [Fraction(p, 100) for p in (36, 4, 7, 3, 5, 5, 12, 28)],
    })
    result = identify_ate(graph, "X", "Y", table)
    if result.status != "identified" or not result.exact:
        raise RuntimeError(result.reason)
    print(result.formula, result.value)
    return result


if __name__ == "__main__":
    main()

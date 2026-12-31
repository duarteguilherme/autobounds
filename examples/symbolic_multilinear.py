"""Independent response blocks in Section 7 of Causal Bounds by Covering."""
from autobounds import DAG, SymbolicProblem


def main():
    problem = SymbolicProblem(DAG("X -> M, M -> Y"))
    for x in (0, 1):
        problem.add_data(f"M(X={x})=1", f"m{x}")
        problem.add_data(f"Y(M={x})=1", f"y{x}")
    a = problem.p("M(X=0)=0&M(X=1)=1")
    b = problem.p("Y(M=0)=0&Y(M=1)=1")
    data = dict(m0=.2, m1=.8, y0=.3, y1=.9)
    for label, target in [("Both", a*b), ("Exactly one", a + b - 2*a*b)]:
        problem.set_estimand(target)
        bounds = problem.solve()
        print(label, bounds.evaluate(data))


if __name__ == "__main__":
    main()

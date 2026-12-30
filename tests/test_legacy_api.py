"""Historical helpers must fail explicitly rather than block or return None."""
import pytest
from autobounds.closedProblem import get_subtraction_bounds
from autobounds.utils import parse_estimand, introduce_prob_into_progr
from autobounds.canonicalModel import canonicalModel


@pytest.mark.parametrize('function,args', [
    (get_subtraction_bounds, (None,) * 6),
    (parse_estimand, (None, None)),
    (introduce_prob_into_progr, (None, None)),
    (canonicalModel().find_index, (None, None)),
])
def test_unimplemented_legacy_helpers_fail_explicitly(function, args):
    with pytest.raises(NotImplementedError):
        function(*args)


def test_historical_query_and_graph_and_export_shortcuts(monkeypatch):
    from io import StringIO
    from autobounds import DAG, Bounder, causalProblem

    dag = DAG("X -> Y")
    monkeypatch.setattr(dag, "plot", lambda: "plotted")
    for constructor in (Bounder, causalProblem):
        problem = constructor(dag)
        assert problem.query("Y(X=1)=1", -1) == problem.p("Y(X=1)=1", sign=-1)
        assert problem.plot_graph() == "plotted"
        problem.add_prob_constraints()
        problem.set_ate("X", "Y")
        stream = StringIO()
        problem.to_pip(stream, sense="min")
        assert stream.getvalue().startswith("MINIMIZE")

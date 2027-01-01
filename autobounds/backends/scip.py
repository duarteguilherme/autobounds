"""SCIP compilation, worker execution, monitoring and temporary-file ownership."""
import json
import os
import tempfile
from functools import reduce
from multiprocessing import get_context
from .scip_logs import solve_scip, parse_bounds_scip, progress_rows_scip
from operator import eq, le, ge

get_symb_func = {'==': eq, '<=': le, '>=': ge}
from ..results import EndpointResult, SolverResult


def run_scip_worker(model, sense, filename, dgp_filename, likelihood=None):
    """Construct native SCIP state in its owning process from picklable data."""
    try:
        compiled = ScipBackend.build_model(model, sense, likelihood)
        solve_scip(compiled, filename, False, dgp_filename)
    except Exception:
        import traceback
        with open(filename, 'a') as stream:
            traceback.print_exc(file=stream)
        raise


class ScipBackend:
    """Numerical polynomial backend; symbolic parameters must first be bound."""
    def __init__(self):
        self.scip_lower_filename = None
        self.scip_upper_filename = None
        self._inspection_models = {}

    def _inspection_model(self, sense):
        """Lazily recreate an unsolved parent-side model for legacy inspection."""
        if sense not in self._inspection_models:
            self._inspection_models[sense] = self.build_model(
                self.compiled_model, sense, self.likelihood)
        return self._inspection_models[sense]

    @property
    def M_lower(self):
        return self._inspection_model('minimize')

    @property
    def M_upper(self):
        return self._inspection_model('maximize')

    @staticmethod
    def supports(model):
        return not model.parameters

    @staticmethod
    def build_model(model, sense, likelihood=None, *, row_names=None):
        from pyscipopt import Model, quicksum
        if model.parameters:
            raise ValueError("Bind symbolic parameters before SCIP compilation")
        compiled = Model()
        variables = {variable.name: compiled.addVar(
            variable.name,
            lb=None if variable.lower is None else float(variable.lower),
            ub=None if variable.upper is None else float(variable.upper),
        ) for variable in model.variables}

        def expression(polynomial):
            return quicksum(float(term.coefficient) * reduce(
                lambda a, b: a * b, (variables[name] for name in term.variables), 1)
                for term in polynomial.terms)

        for index, constraint in enumerate(model.constraints):
            row = get_symb_func[constraint.relation](expression(constraint.expression), 0)
            compiled.addCons(row, name=row_names[index] if row_names else "")
        if likelihood is not None:
            from pyscipopt import log
            compiled.addCons(quicksum(-w*log(variables[name])
                                      for name, w in likelihood.counts.items())
                             <= likelihood.budget)
        # SCIP requires a linear objective; use a free auxiliary for general models.
        objective = expression(model.objective)
        if model.objective.degree > 1:
            name = '_autobounds_objective'
            while name in variables:
                name += '_'
            auxiliary = compiled.addVar(name, lb=None, ub=None)
            compiled.addCons(auxiliary == objective)
            objective = auxiliary
        compiled.setObjective(objective, sense=sense)
        return compiled

    @staticmethod
    def _result(bounds, dgps=None):
        return SolverResult(EndpointResult.from_dict(bounds[0]),
                            EndpointResult.from_dict(bounds[1]), bounds[2], bounds[3], dgps)

    def solve(self, model, *, verbose=True, epsilon=-10, theta=0.01,
              maxtime=None, debug=False, return_dgps=False, track_progress=False, likelihood=None):
        from contextlib import ExitStack
        from ..support import eliminate_zero_variables
        model = eliminate_zero_variables(model)
        self.progress = None
        self.compiled_model = model
        self.likelihood = likelihood
        self._inspection_models.clear()
        if not self.supports(model):
            raise ValueError("SCIP requires a numeric model; bind symbolic parameters first")
        from .scip_workers import active_workers
        workers = active_workers.get()
        ctx = get_context('spawn')
        previous_paths = self.scip_lower_filename, self.scip_upper_filename
        processes = []
        with ExitStack() as stack:
            directory = '.' if debug else stack.enter_context(
                tempfile.TemporaryDirectory(prefix='autobounds-scip-'))
            self.scip_lower_filename = os.path.join(directory, '.lower.log')
            self.scip_upper_filename = os.path.join(directory, '.upper.log')
            dgp_paths = ([os.path.join(directory, '.lower.dgps.json'),
                          os.path.join(directory, '.upper.dgps.json')]
                         if return_dgps else [None, None])
            paths = [self.scip_lower_filename, self.scip_upper_filename]
            try:
                for path in paths + [path for path in dgp_paths if path is not None]:
                    with open(path, 'w'):
                        pass
                for sense, path, dgp_path in zip(
                        ('minimize', 'maximize'), paths, dgp_paths):
                    args = (model, sense, path, dgp_path, likelihood)
                    if workers is None:
                        process = ctx.Process(target=run_scip_worker, args=args)
                        processes.append(process)
                        process.start()
                    else:
                        processes.append(workers.submit(args))
                bounds = parse_bounds_scip(
                    *processes, filelower=paths[0], fileupper=paths[1],
                    epsilon=epsilon, theta=theta, maxtime=maxtime, verbose=verbose,
                    summary_grace=0.05 if workers is not None else 0)
                if track_progress or debug:
                    self.progress = []
                    for path, endpoint in zip(paths, bounds[:2]):
                        rows = progress_rows_scip(path)
                        if endpoint.get("end") == 1:
                            rows.append(endpoint)
                        self.progress.append(rows)
                dgps = None
                if return_dgps:
                    dgps = {name: self._load_dgp(path)
                            for name, path in zip(('lower', 'upper'), dgp_paths)}
                    for endpoint in dgps.values():
                        if endpoint.get('status') == 'ok' and isinstance(endpoint.get('values'), dict):
                            endpoint['values'] = model.restore_solution(endpoint['values'])
                return self._result(bounds, dgps)
            except Exception as exc:
                raise RuntimeError(f"SCIP worker execution failed: {exc}") from exc
            finally:
                for process in processes:
                    try:
                        if process.is_alive():
                            process.terminate()
                        process.join()
                    except Exception:
                        # A process whose start failed cannot be joined.
                        pass
                if not debug:
                    self.scip_lower_filename, self.scip_upper_filename = previous_paths

    @staticmethod
    def _load_dgp(path):
        if path is None or not os.path.exists(path):
            return {"status": "missing", "values": {}}
        try:
            with open(path) as stream:
                data = json.load(stream)
            return data if isinstance(data, dict) else {"status": "invalid_format", "values": {}}
        except (OSError, ValueError):
            return {"status": "parse_error", "values": {}}

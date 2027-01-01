from .complexity import DEFAULT_MAX_PARAMETERS, prefer_marginals
from .Q import Query, Q, sub_list
from .Program import MISSING_ESTIMAND, Program
from .outcome import ate_query, outcome_scores
from .DAG import DAG
from .Parser import Parser
import numpy as np
import pandas as pd
from copy import deepcopy
from itertools import product
from functools import reduce
from numpy import log

# Shared helpers are independent of the orchestration facade.
from .data_utils import (
    generate_posterior_beta,
    generate_mn_sample,
    solve_gaussian,
    solve_kl_p,
    get_dirichlet_sample,
    simplify_first_nodes,
    replace_first_nodes,
    transform_constraint,
    get_constraint_from_row,
    get_query_data_do,
    get_summary_from_raw,
    normalize_raw_do,
)

class Bounder:
    def __init__(self, dag, number_values=None, *, max_parameters=DEFAULT_MAX_PARAMETERS,
                 response_formulation="auto"):
        """
        Auto uses compatible response marginals for large supported models.
        Set response_formulation="full" to access named response strata.

        Causal problem has to have three elements: 
            a) canonicalModel: a canonical model;
            b) estimand to be optimized over;
            c.1) data;
            c.2) other constraints;
        sense is not mandatory anymore, but a function optimize that users can choose sense and optimizer.
        A parser needs to be included to translate expressions to canonicalModel language
        unconf_roots corresponds to roots for which we have data 
        """
        number_values = dict(number_values or {})
        self.dag = dag
        if response_formulation not in ("auto", "full", "marginal"):
            raise ValueError("response_formulation must be 'auto', 'full' or 'marginal'")
        self._auto_response = response_formulation == "auto"
        self.last_response_plan = None
        if self._auto_response:
            response_formulation = (
                "marginal" if prefer_marginals(dag, number_values) else "full"
            )
        if response_formulation == "marginal":
            from .marginal import MarginalParser, supports_marginals
            if not supports_marginals(dag):
                response_formulation = "full"
        self.response_formulation = response_formulation
        if response_formulation == "marginal":
            self.Parser = MarginalParser(dag, number_values, max_parameters)
            self._independence_templates = ()
        else:
            self.Parser = Parser(dag, number_values, max_parameters=max_parameters)
        self.canModel = self.Parser.canModel
        self.add_indep_constraints()
        self.number_values = { }
        for i in dag.V:
            self.number_values[i] = number_values[i] if i in number_values.keys() else 2
        self.parameters = [ (1, x) for x in self.canModel.parameters ]
        # self.parameters is exactly the same as self.canModel.parameters
        # the difference is self.parameters will keep track if parameters will not be used
        # this will be used to remove parameters that are not used in the final polynomial program
        self._rectangular_data = False
        self.last_formulation = None
        self.estimand = None
        self.constraints = [ ]
        self.unconf_first_nodes = [ ]
        self.zero_parameters = set()
        self.safe_min = 0.0001 # This is a safe minimum to avoid division by zero
        self.maxtime, self.theta = None, 0.01  # There is no maximum time a program will be running

    def _root_name(self, node, value):
        """Match known root probabilities to the selected response encoding."""
        if self.response_formulation == "marginal":
            return self.Parser.root_name(node, value)
        return node + str(value)

    def _copy_for_replay(self):
        """Copy sample-dependent state while sharing read-only model structure.

        Replay operations change constraints, coefficients and excluded response
        types, but not the graph or canonical parser. Query-cache entries in a
        replay parser are immutable; each query still returns fresh Q objects.
        """
        shared = (self.dag, self.canModel, self.Parser)
        return deepcopy(self, {id(value): value for value in shared})

    def calc_bounds_sample(self, prob, cond = [], verbose = False, limits   = [None, None]):
        """
        This method exists to solve the bounds problem
        for not hardcoded causalProblem

        This will require a copy of self
        """
        newproblem = deepcopy(self)
#        if self.covariates is not None:
#            datam = pd.DataFrame([ k.split('_') for k in newproblem.category_decoder.values() ], 
#                                            columns = newproblem.y_columns)
#        else:
#            datam = get_summary_from_raw(self.datam)
        datam = deepcopy(self.backbone_dataset)
        datam['prob'] = prob 
        if len(cond) > 0:
            datam = deepcopy(self.input_data)
            datam['prob'] = prob
        newproblem.load_data(datam, cond = cond)
        newprogram = newproblem.write_program()
        bounds = newprogram.run_scip(verbose = verbose, limits = limits, maxtime=self.maxtime, theta = self.theta)
        try:
            return (bounds[0]['dual'], bounds[1]['dual'])
        except:
            return (np.nan, np.nan)

    def is_active(self, expr = '', ind = '', dep = ''):
        """ Call Parser.is_active()
        
        This is not just a wrapper -- it also returns a list of parameters into a query where each happens one time
        """
        params = [ Query(i) for i in self.Parser.is_active(expr, ind, dep) ]
        return reduce(lambda a,b : a + b, params)

    def identify(self, *, fallback="none", maxtime=None):
        """Check whether exact reduction fixes the target on a feasible model.

        Retains all data and assumptions. Request fallback="bounds" to solve
        the original model if the point check is inconclusive.
        """
        from .identification import identify_model
        if self.estimand is None:
            raise ValueError(MISSING_ESTIMAND)
        return identify_model(self.compile(), fallback=fallback, maxtime=maxtime)

    def solve(self, ci = False, nsamples = 10, maxtime = None, theta = 0.01,
              verbose_optimizer = False, verbose_result = True, limits = [None, None],
              return_dgps = False):
        """ Wrapper for causalProblem.write_program().solve()
        """
        if maxtime is not None:
            self.maxtime = maxtime
        if self.estimand is None:
            raise ValueError(MISSING_ESTIMAND)
        point_output = self.write_program().run_scip(
            maxtime=maxtime,
            theta=theta,
            verbose=verbose_optimizer,
            limits=limits,
            return_dgps=return_dgps,
        )
        if return_dgps:
            point_bounds, dgps = point_output
        else:
            point_bounds = point_output
            dgps = None
        try:
            self.point_lb_dual = point_bounds[0]['dual']
            self.point_ub_dual = point_bounds[1]['dual']
            self.point_lb_primal = point_bounds[0]['primal']
            self.point_ub_primal = point_bounds[1]['primal']
        except:
            self.point_lb_dual, self.point_ub_dual = np.nan, np.nan
            self.point_lb_primal, self.point_ub_primal = np.nan, np.nan
        if verbose_result:
            print(f"Point estimates\n")
            print(f"Dual: [{self.point_lb_dual}, {self.point_ub_dual}]")
            print(f"Primal: [{self.point_lb_primal}, {self.point_ub_primal}]")
        if not ci:
            result = {
                "point lb dual": self.point_lb_dual,
                "point ub dual": self.point_ub_dual,
                "point lb primal": self.point_lb_primal,
                "point ub primal": self.point_ub_primal
            }
            if return_dgps:
                result["dgps"] = dgps
            return result
        if ci:
            raise NotImplementedError(
                "Confidence intervals are handled by causalProblem. Use causalProblem.solve(ci=True)."
            )

    def query(self, expr, sign=1):
        """Compatibility wrapper for historical query(expr, sign) calls."""
        return self.p(expr, sign=sign)

    def plot_graph(self):
        """Display the causal graph using the optional plotting dependencies."""
        return self.dag.plot()

    def to_pip(self, filename, sense="max"):
        """Export the current numerical program to a PIP file or StringIO."""
        return self.write_program().to_pip(filename, sense=sense)

    def p(self, event, cond = None, sign = 1):
        """ 
        Wrapper for Parser.p
        """
        query = self.Parser.p(event, cond, sign)
        # A single event can expand into products of response probabilities.
        query._product = False
        return query

    def E(self, event, cond = None):
        """ Wrapper to calculate expected values 
        """
        event = event.strip()
        # Example: E(event = "Y(A=0)")
        main_var = event.split('(')[0]  # "Y" 
        second_part  = event.split(')')  # splits "Y(A=0)" -> "Y(A=0" and "",  "Y(A=0)=1" -> "Y(A=0" and "=1"
        if ',' in main_var:
            raise Exception('Issue: more than one variable introduced')
        if '-' in event:
            raise Exception('.E does not accept - terms. Construct expectations separately and then take the difference.')
        if len(second_part) > 1:
            if '=' in second_part[-1]:
                raise Exception('.E does not accept = terms. Did you mean to use .p?')
            elif len(second_part[-1]) > 0:
                raise Exception('Unexpected input in .E')
        # Every outcome level must use the same conditioning population.
        result = self.p(f"{event}=1", cond)
        for i in range(2, self.number_values[main_var]):
            result = result + Q(i) * self.p(f"{event}={i}", cond)
        return result

    def set_ate(self, ind, dep, cond=None, *, outcome_values=None):
        """Contrast mean outcome scores under treatment 1 and 0.

        Scores default to the category codes 0 through K-1. Supply one
        outcome_values entry per code to express the effect in other units.
        """
        scores = outcome_scores(self.number_values[dep], outcome_values)
        self.set_estimand(ate_query(self, ind, dep, scores, cond))
        self._ate_span = max(scores) - min(scores)

    def write_program(self, *, preserve_rows=False):
        """Build a program, allowing constraint inspection before setting an estimand."""
        program = Program()
        program._preserve_rows = preserve_rows
        program._missing_estimand = self.estimand is None
        self.check_constraints()
        program.parameters = [
                x[1]
                for x in self.parameters
                if x[1] not in self.zero_parameters
            ] + [ 'objvar']
        program.constraints = [
                transform_constraint(x, self.zero_parameters )
                for x in self.constraints
                ]
        from .model import Variable
        root_values = {}
        for name, value in self.unconf_first_nodes:
            root_values.setdefault(name, value)
        program._zero_variables = tuple(
            Variable(name) for _, name in self.parameters
            if name in self.zero_parameters and root_values.get(name, 0) == 0
        )
        from .response_independence import append_independences
        append_independences(program, self._independence_templates,
                             self.zero_parameters, project=self._rectangular_data)
        if self.response_formulation == "marginal":
            self.last_response_plan = self.Parser.append_tables(
                program, automatic=self._auto_response, project=self._rectangular_data)
        else:
            self.last_response_plan = {
                "formulation": "full", "parameters": len(self.canModel.parameters)
            }
        if not preserve_rows:
            program.optimize_remove_numeric_lines()
        return program
        
    def add_parameter(self, param_name):
        self.parameters += [(1, param_name)] 
    
    def compile(self):
        """Compile the declared numerical problem into an immutable model."""
        return self.write_program().compile()

    def check_constraints(self):
        """ 
        Check all constraints 
        and replace values for unconf_first_nodes
        """
        self.constraints = [ [ replace_first_nodes(self.unconf_first_nodes, y) 
            for y in x ]  
                for x in self.constraints ] 
    
    def add_prob_constraints(self):
        """
        This method is a default method to say that all the strata
        in one c-component has to sum to 1 (Kolmogorov)
        """
        # unconf_nodes is definitely important, because it 
        # handles the simplification everytime the first ancestrals
        # are not confounded (they are divided)
        if self.response_formulation == "marginal":
            # Each response table is normalized when its scope is known.
            return
        unconf_nodes = {x[0] for x in self.unconf_first_nodes}
        not_0_parameters = {x[1] for x in self.parameters
                            if x[1] not in self.zero_parameters}
        for c in self.Parser.c_parameters:
            # Iterative over c_components
            prob_constraints = [ (1, [ x ]) 
                        for x in c
                if x in not_0_parameters 
                and x not in unconf_nodes ] 
            # Excluding a whole district is a contradiction, unless its
            # probabilities have been substituted as observed roots.
            if prob_constraints or not unconf_nodes.intersection(c):
                prob_constraints += [ (-1.0, ['1'])]
                if (not self._rectangular_data or
                        prob_constraints + [(1, ['=='])] not in self.constraints):
                    self.add_constraint(Q(prob_constraints))
    
    def load_data_gaussian(self, data, N = 0, alpha = 0.05, cond = [ ], optimize = True, data_name = 'qp'):
        """ It accepts a file 
        """
        if N == 0:
            raise Exception("N cannot be 0!")
        datam = data if isinstance(data, pd.DataFrame) else pd.read_csv(data) 
        cond_data = datam[cond] if len(cond) > 0 else [ ]
        columns = [ x for x in datam.columns if x in list(self.dag.V) ]  + ['prob']
        datam = datam[columns]
        column_rest = [x for x in columns if x!= 'prob']
        grouped_data = datam.groupby(column_rest).sum()['prob'].reset_index()
        index, k, constraint = solve_gaussian(N, grouped_data['prob'], alpha, index = data_name)
        for i, row in grouped_data.iterrows():
            print(index + '_' + str(i))
            self.add_parameter(index + '_' + str(i))
            self.add_constraint(
                    get_constraint_from_row(row[column_rest], 
                                            index + '_' + str(i),
                                            self, 
                                            cond_data, 
                                            i))
        sum_qs = Query(-1)
        for i in range(k):
            sum_qs = sum_qs + Query(index + '_' + str(i)) 
        self.add_constraint(sum_qs)
        self.add_constraint(Query(constraint), "<=")
        if optimize:
            simplify_first_nodes(self, self.dag, datam, cond)
    
    def load_data_kl(self, data, N = 0, alpha = 0.05, cond = [ ], optimize = True):
        """ It accepts a file 
        """
        if N == 0:
            raise Exception("N cannot be 0!")
        datam = data if isinstance(data, pd.DataFrame) else pd.read_csv(data) 
        cond_data = datam[cond] if len(cond) > 0 else [ ]
        columns = [ x for x in datam.columns if x in list(self.dag.V) ]  + ['prob']
        datam = datam[columns]
        column_rest = [x for x in columns if x!= 'prob']
        grouped_data = datam.groupby(column_rest).sum()['prob'].reset_index()
        K = grouped_data.shape[0]
        for i, row in grouped_data.iterrows():
            min_max_kl = solve_kl_p(ns = N, alpha = alpha, K = K,
                    o = row['prob'] )
            self.add_constraint(
                    get_constraint_from_row(row[column_rest], 
                                            min_max_kl[0],
                                            self, 
                                            cond_data, 
                                            i), ">=")
            self.add_constraint(
                    get_constraint_from_row(row[column_rest], 
                                            min_max_kl[1],
                                            self, 
                                            cond_data, 
                                            i), "<=")
        if optimize:
            simplify_first_nodes(self, self.dag, datam, cond)
    
    def load_data_do(self, datam, do = [ ], optimize = True):
        for i in datam.groupby(do)['prob'].sum().tolist():
            if i != 1:
                raise Exception('Probabilities do not sum up to 1')
        for i in datam.columns:
            if i != 'prob':
                if i not in list(self.dag.V):
                    raise Exception('Included columns that do not exist in the causal model')
        cols = [ i for i in datam.columns if i != 'prob' and i not in do ]
        for i, row in datam.iterrows():
            self.add_constraint(get_query_data_do(row, cols, do, self) -
                                Query(float(row['prob']))
                                )
    
    def load_data(self, summary=None, raw=None, cond=[], do=[], optimize=True,
                  covariates=None, *, formulation="auto"):
        """Load probability constraints from a DataFrame or CSV.

        Auto uses linear block equations for eligible complete observational
        summaries. Other inputs, including optimize=False, use joint equations.
        Inspect last_formulation for the most recently loaded table.

        The joint formulation accepts a summary with a prob column or raw
        records. Use cond for conditional tables and do for interventions.
        With optimize=True it substitutes eligible root probabilities.

        The rectangular formulation takes a complete observational summary
        with explicit zero cells. It replaces products by linear block sums
        and includes normalization, independently of optimize. Assumptions
        and within-district independences still apply.
        """
        if formulation not in ("auto", "joint", "rectangular"):
            raise ValueError("formulation must be 'auto', 'joint' or 'rectangular'")
        if formulation == "rectangular" and (len(cond) or len(do) or raw is not None):
            raise ValueError("Use a joint summary table without raw, cond or do")
        if covariates is not None:
            raise ValueError("covariates are handled by causalProblem.read_data(), not Bounder.load_data().")
        if summary is not None:
            data = summary
            datam = data if isinstance(data, pd.DataFrame) else pd.read_csv(data) 
        else:
            if raw is not None:
                data = raw
                datam = data if isinstance(data, pd.DataFrame) else pd.read_csv(data)
                if do:
                    datam, do = normalize_raw_do(datam, do, self.number_values)
                datam = get_summary_from_raw(datam, do=do)
            else:
                raise Exception("Data was not introduced!")
        rows = None
        roots = []
        if formulation == "rectangular":
            from .rectangular import rectangular_rows
            rows = rectangular_rows(self, datam)
        elif (formulation == "auto" and optimize and raw is None
              and not len(cond) and not len(do)):
            from .rectangular import automatic_rows
            rows, roots = automatic_rows(self, datam)
        if rows is not None:
            self.datam = datam.copy(deep=True)
            self.data_cond = []
            self._rectangular_data = True
            self.unconf_first_nodes.extend(roots)
            self.zero_parameters.update(name for name, _ in roots)
            self.constraints.extend(rows)
            self.add_prob_constraints()
            self.last_formulation = "rectangular"
            return
        self.datam = datam.copy(deep=True)
        self.data_cond = list(cond)
        if len(do) >= 1:
            if len(cond) >= 1:
                raise Exception('Data with cond and do at the same are not implemented yet')
            self.load_data_do(datam, do = do, optimize = True)
            self.last_formulation = "joint"
            return None
        cond_data = datam[cond] if len(cond) > 0 else [ ]
        columns = [ x for x in datam.columns if x in list(self.dag.V) ]  + ['prob']
        datam = datam[columns]
        column_rest = [x for x in columns if x!= 'prob']
        grouped_data = datam.groupby(column_rest).sum()['prob'].reset_index()
        if len(cond) > 0:
            for i, row in cond_data.drop_duplicates().iterrows():
                self.add_constraint(self.p('&'.join(
                                     [ f'{k}={int(row[k])}'
                                     for k in cond_data.columns ] )),
                                     '>=', 
                                     self.safe_min)
        for i, row in grouped_data.iterrows():
            #  ISSUE: need to add constraints for numeric tolerance
            # For instance if P(Y=1,X=0|M=1),
            # then P(M=1) >= 0.0001 for numeric stability
            self.add_constraint(
                    get_constraint_from_row(row[column_rest], 
                                            row['prob'], 
                                            self, 
                                            cond_data, 
                                            i))
        # Observing each root level is insufficient for substituting its
        # marginal when some joint cells are unreported. Keep the equations
        # and simplex in that case, including for inconsistent totals.
        masses = grouped_data["prob"]
        if (optimize and not len(cond) and (masses >= 0).all()
                and abs(masses.sum() - 1) <= 1e-12):
            simplify_first_nodes(self, self.dag, datam, cond)
        self.last_formulation = "joint"
    
    def set_p_to_zero(self, parameter_list):
        """Declare an impossible event or explicitly zero named strata.

        General Q expressions remain constraints: signed contrasts and products
        cannot safely be converted into a list of zero marginal probabilities.
        """
        if isinstance(parameter_list, Q):
            self.add_constraint(parameter_list, '==')
            return
        if not isinstance(parameter_list, list):
            raise TypeError('Expected a Q expression or a list of stratum names')
        declared = {name for _, name in self.parameters}
        unknown = set(parameter_list) - declared
        if unknown and self.response_formulation == "marginal":
            raise ValueError('Named strata require response_formulation="full". '
                             'Alternatively, pass a probability event to set_p_to_zero.')
        if unknown:
            raise ValueError(f'Unknown strata: {sorted(unknown)}')
        for name in dict.fromkeys(parameter_list):
            # Retain the assumption so later root substitution cannot erase
            # a conflict between an observed marginal and an excluded stratum.
            self.constraints.append([(1, [name]), (1, ['=='])])
        self.zero_parameters.update(parameter_list)

    def _constraint_implies_zero_parameters(self, constraint, symbol):
        if symbol != '==':
            return None
        if constraint._cond is not None:
            return None
        if len(constraint._event) == 0:
            return None
        if any(term[1] == ['1'] or term[1] == [1] for term in constraint._event):
            return None
        if any(len(term[1]) != 1 for term in constraint._event):
            return None
        declared = {name for _, name in self.parameters}
        if any(term[1][0] not in declared for term in constraint._event):
            return None
        scalars = [term[0] for term in constraint._event]
        if any(s == 0 for s in scalars):
            return None
        if not (all(s > 0 for s in scalars) or all(s < 0 for s in scalars)):
            return None
        return [term[1][0] for term in constraint._event]

    def add_assumption(self, constraint, symbol = "==", constraint2 = None):
        if constraint2 is not None:
            if not isinstance(constraint2, Q): # Do type checking
                constraint2 = Q(constraint2) 
        self.add_constraint(constraint, symbol, constraint2)
    
    def add_constraint(self, constraint, symbol = '==', constraint2 = None):
        """
        Input: a Q statement. For example Q([(-1, ['X1111', 'Z1']), (2, ['X1111'])])
    
        Symbol argument indicates if constraint will be an equality 
        or inequality. The default parameter will be an equality
        """
        if not isinstance(constraint, Q):
            raise TypeError('Constraint must be a Q object')
        if constraint2 is not None:
            constraint -= constraint2 
        implied_zero_parameters = self._constraint_implies_zero_parameters(constraint, symbol)
        if implied_zero_parameters is not None:
            self.set_p_to_zero(implied_zero_parameters)
            return None
        # After right-hand side is 0, then the denominator can be ignored
        self.constraints.append(constraint._event + [ (1, [ symbol ] )])
        if constraint._cond is not None:
            self.constraints.append(sub_list(constraint._cond, 
                                             [(1 * self.safe_min, ['1'])] 
                                             )  + [ (1, [ '>=' ] )] )
        # An alternative is to check all the parameters for cond, and make them >= 0.001, when setting up the problem
        # Maybe the multiplicative constraint is already the best solution however
    
    def set_estimand(self,estimand, div = None):
        """
        Input: an expression similar to a constraint
        This algorithm there will 
        add estimand as a constraint with a new variable 
        objvar that will be added as a parameter.
        If the estimand is conditioned, then this condition 
        is multiplied by objvar, according to the algebraic formula.
        P(Y|X) = P(Y,X)/P(X) = objvar, then P(Y,X) - P(X) * objvar = 0
        """
        self.estimand = estimand
        self._ate_span = None
        self._has_denominator = div is not None or getattr(estimand, "_cond", None) is not None
        self.add_prob_constraints()
        if div is None:
            div = Query(1)
        else:
            self.add_constraint(div - self.safe_min, ">=")
        self.add_constraint(self.estimand -  (Query('objvar') * div ))
    
    def check_indep(self, c):
        """
        In a certain c-component 'c',
        check for possible independencies among 
        response variables
        ------
        Input: c-component
        Output: independent response variable tuples
        """
        c = list(c)
        if len(c) < 3:
            return []
        res = []
        for i in range(len(c)-1):
            for j in range(i+1, len(c)):
                if len(
                        self.dag.find_parents_u(c[i]).intersection(
                        self.dag.find_parents_u(c[j])
                        )) == 0:
                    res.append({c[i],c[j]})
        return res
    
    def add_indep_constraints(self):
        """Prepare graph-implied response independences (also done automatically).

        Constraints are emitted into each fresh Program, so repeated calls and
        inference replay do not accumulate duplicate declarations.
        """
        if not hasattr(self, '_independence_templates'):
            from .response_independence import independence_templates
            self._independence_templates = independence_templates(self.canModel)

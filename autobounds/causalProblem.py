from .workflows.continuous import ContinuousOutcomeWorkflow, continuous_grid
from .workflows.inference import InferenceWorkflow
from .workflows.replay import ReplayWorkflow
from .data_utils import (
    generate_posterior_beta, generate_mn_sample, get_summary_from_raw,
    multiply_matrix_gaussian, solve_gaussian, solve_kl_p, get_dirichlet_sample,
    simplify_first_nodes, replace_first_nodes, transform_constraint,
    get_constraint_from_row, get_query_data_do,
)
from .Bounder import Bounder
from .complexity import DEFAULT_MAX_PARAMETERS
from .Q import Query, Q, sub_list
from .Program import Program
from .DAG import DAG
from .Parser import Parser
import numpy as np
import pandas as pd
from copy import deepcopy
import inspect
import warnings
from .results import print_point_bounds


class respect_to:
    """Temporarily bind common problem methods in the caller's module."""
    def __init__(self, problem):
        self.problem = problem
        self.globals = inspect.currentframe().f_back.f_globals
        self._names = (
            "p",
            "E",
            "add_assumption",
            "set_estimand",
            "set_ate",
            "solve",
            "load_data",
            "read_data",
            "is_active",
        )
        self._previous = {}
        self._created = set()

    def __enter__(self):
        for name in self._names:
            if name in self.globals:
                self._previous[name] = self.globals[name]
            else:
                self._created.add(name)
            self.globals[name] = getattr(self.problem, name)
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        for name in self._names:
            if name in self._previous:
                self.globals[name] = self._previous[name]
            elif name in self._created and name in self.globals:
                del self.globals[name]


class causalProblem:
    """
    Orchestrator for one or more Bounder objects.

    Backward compatibility:
    - Existing single-problem calls are proxied to the implicit default bounder.
    """

    _INTERNAL_ATTRS = {
        "_continuous_workflow", "_inference_workflow", "_replay_workflow",
        "_default_bounder", "_max_parameters", "_response_formulation",
        "_bounders",
        "_bounder_order",
        "_proxy_warned",
        "_operation_log",
        "_is_replaying",
        "_has_covariates",
        "_read_data_state",
        "K",
        "covariates",
        "inference",
        "categorical",
        "main_model",
        "_used_discrete_covariate_path",
        "_covariate_support_size",
        "continuous_outcome",
        "continuous_bins", "outcome_range", "bin_edges",
        "continuous_method",
        "_continuous_outcome_name",
        "_continuous_estimand",
        "_continuous_bin_specs",
    }

    def __init__(
        self,
        dag,
        number_values = None,
        continuous_outcome = False,
        continuous_bins = None,
        continuous_method = None,
        *,
        outcome_range=None,
        bin_edges=None,
        max_parameters=DEFAULT_MAX_PARAMETERS,
        response_formulation="auto",
    ):
        if not continuous_outcome and (outcome_range is not None or bin_edges is not None):
            raise ValueError("outcome_range and bin_edges require continuous_outcome")
        continuous_bins, edges = continuous_grid(continuous_bins, outcome_range, bin_edges)
        self.bin_edges = edges
        self.outcome_range = (edges[0], edges[-1]) if edges is not None else None
        if continuous_method is None:
            continuous_method = "joint" if edges is not None else "midpoint"
        if continuous_method == "joint" and edges is None:
            raise ValueError("Joint bounds require outcome_range or bin_edges")
        if continuous_method == "conservative_binarized":
            continuous_method = "conservative_threshold"
        if continuous_method not in {"joint", "ymax_ymin", "midpoint", "conservative", "conservative_threshold"}:
            raise ValueError(
                "continuous_method must be one of {'joint', 'ymax_ymin', 'midpoint', 'conservative', 'conservative_threshold'}."
            )
        if isinstance(continuous_outcome, str):
            continuous_outcome_name = continuous_outcome
            continuous_outcome_flag = True
        else:
            continuous_outcome_name = None
            continuous_outcome_flag = bool(continuous_outcome)
        if edges is not None and continuous_outcome_name is not None:
            number_values = dict(number_values or {})
            number_values[continuous_outcome_name] = continuous_bins
        self._max_parameters = max_parameters
        self._response_formulation = response_formulation
        default = Bounder(dag, number_values, max_parameters=max_parameters,
                          response_formulation=response_formulation)
        object.__setattr__(self, "_default_bounder", default)
        object.__setattr__(self, "_bounders", {})
        object.__setattr__(self, "_bounder_order", [])
        object.__setattr__(self, "_proxy_warned", False)
        object.__setattr__(self, "_operation_log", [])
        object.__setattr__(self, "_is_replaying", False)
        object.__setattr__(self, "_has_covariates", False)
        object.__setattr__(self, "_read_data_state", None)
        object.__setattr__(self, "K", 20)
        object.__setattr__(self, "covariates", None)
        object.__setattr__(self, "inference", False)
        object.__setattr__(self, "categorical", True)
        object.__setattr__(self, "main_model", None)
        object.__setattr__(self, "_used_discrete_covariate_path", False)
        object.__setattr__(self, "_covariate_support_size", None)
        object.__setattr__(self, "continuous_outcome", continuous_outcome_flag)
        object.__setattr__(self, "continuous_bins", int(continuous_bins))
        object.__setattr__(self, "continuous_method", continuous_method)
        object.__setattr__(self, "_continuous_outcome_name", continuous_outcome_name)
        object.__setattr__(self, "_continuous_estimand", None)
        object.__setattr__(self, "_continuous_bin_specs", None)
        object.__setattr__(self, "_continuous_workflow", ContinuousOutcomeWorkflow(self))
        object.__setattr__(self, "_inference_workflow", InferenceWorkflow(self))
        object.__setattr__(self, "_replay_workflow", ReplayWorkflow(self))

    def _new_child_problem(self, dag, number_values):
        """Construct component problems without imposing subclass constructors."""
        return causalProblem(dag, number_values, max_parameters=self._max_parameters,
                             response_formulation=self._response_formulation)

    def _continuous_threshold_weights(self):
        return self._continuous_workflow._continuous_threshold_weights()

    def _build_continuous_weighted_problem(self, ind, dep, representatives, cond=None,
                                           control_scores=None):
        return self._continuous_workflow._build_continuous_weighted_problem(
            ind, dep, representatives, cond, control_scores)

    def _build_continuous_component_problem(self, ind, dep, treatment_value, representatives, cond=None):
        return self._continuous_workflow._build_continuous_component_problem(
            ind, dep, treatment_value, representatives, cond)

    def _build_threshold_component_problem(self, ind, dep, cutoff, treatment_value, cond=None):
        return self._continuous_workflow._build_threshold_component_problem(
            ind, dep, cutoff, treatment_value, cond)

    def _subsample_rows(self, df, subsample_rate, subsample_size, random_state=None):
        return self._inference_workflow._subsample_rows(df, subsample_rate, subsample_size, random_state)

    def _resolve_subsample_size(self, n, subsample_rate, subsample_size):
        return self._inference_workflow._resolve_subsample_size(n, subsample_rate, subsample_size)

    def _allocate_strata_counts(self, counts, m):
        return self._inference_workflow._allocate_strata_counts(counts, m)

    def _subsample_rows_stratified(self, *args, **kwargs):
        return self._inference_workflow._subsample_rows_stratified(*args, **kwargs)

    def _run_subsampling_replication(self, *args, **kwargs):
        return self._inference_workflow._run_subsampling_replication(*args, **kwargs)

    def _prepare_replay_context(self, *args, **kwargs):
        return self._replay_workflow._prepare_replay_context(*args, **kwargs)

    def _solve_from_operation_log(self, *args, **kwargs):
        return self._replay_workflow._solve_from_operation_log(*args, **kwargs)

    def _solve_with_subsampling_ci(self, *args, **kwargs):
        return self._inference_workflow._solve_with_subsampling_ci(*args, **kwargs)

    def _warn_proxy(self):
        if not self._proxy_warned:
            warnings.warn(
                "Accessing single-problem APIs through causalProblem is kept for "
                "backward compatibility. Prefer explicit Bounder usage via "
                "get_bounder('default') or Bounder(...) for new code.",
                PendingDeprecationWarning,
                stacklevel=3,
            )
            object.__setattr__(self, "_proxy_warned", True)

    def __getattr__(self, name):
        default = self.__dict__.get("_default_bounder")
        if default is None:
            raise AttributeError(name)
        attr = getattr(default, name)
        if callable(attr):
            self._warn_proxy()
        return attr

    def __setattr__(self, name, value):
        if name in self._INTERNAL_ATTRS:
            object.__setattr__(self, name, value)
            return
        default = self.__dict__.get("_default_bounder")
        if default is not None and hasattr(default, name):
            setattr(default, name, value)
            return
        object.__setattr__(self, name, value)

    @property
    def bounders(self):
        return [self._default_bounder] + [self._bounders[k] for k in self._bounder_order]

    def list_bounders(self):
        return ["default"] + self._bounder_order.copy()

    def get_bounder(self, name = "default"):
        if name == "default":
            return self._default_bounder
        if name not in self._bounders:
            raise KeyError(f"Unknown bounder '{name}'. Available: {self.list_bounders()}")
        return self._bounders[name]

    def add_bounder(self, bounder, name=None, replace=False):
        if name is None:
            name = f"bounder_{len(self._bounder_order) + 1}"
        if name == "default":
            raise ValueError("'default' is reserved for the implicit primary bounder.")
        if not isinstance(bounder, Bounder):
            raise TypeError("bounder must be an instance of Bounder.")
        if name in self._bounders and not replace:
            raise ValueError(f"Bounder '{name}' already exists. Use replace=True to overwrite.")
        if name not in self._bounders:
            self._bounder_order.append(name)
        self._bounders[name] = bounder
        return bounder

    def new_bounder(self, dag=None, number_values=None, name=None):
        if dag is None:
            dag = deepcopy(self._default_bounder.dag)
        if number_values is None:
            number_values = deepcopy(self._default_bounder.number_values)
        bounder = Bounder(dag, number_values, max_parameters=self._max_parameters,
                          response_formulation=self._response_formulation)
        self.add_bounder(bounder, name=name)
        return bounder

    def solve_bounders(self, *args, **kwargs):
        results = {}
        for name in self.list_bounders():
            results[name] = self.get_bounder(name).solve(*args, **kwargs)
        return results

    # Explicit backward-compatible wrappers for single-bounder operations.
    def p(self, *args, **kwargs):
        return self._default_bounder.p(*args, **kwargs)

    def E(self, *args, **kwargs):
        return self._default_bounder.E(*args, **kwargs)

    def set_estimand(self, *args, **kwargs):
        out = self._default_bounder.set_estimand(*args, **kwargs)
        object.__setattr__(self, "_continuous_estimand", None)
        self._replay_workflow._record_operation("set_estimand", args, kwargs)
        return out

    def set_ate(self, *args, **kwargs):
        """Set a mean difference. For discrete Y, outcome_values[k] scores category k."""
        if self.continuous_outcome and kwargs.get("outcome_values") is not None:
            raise ValueError("outcome_values applies only to discrete outcomes")
        if self.continuous_outcome:
            bound = inspect.signature(self._default_bounder.set_ate).bind(*args, **kwargs)
            ind, dep = bound.arguments["ind"], bound.arguments["dep"]
            cond = bound.arguments.get("cond")
            if self._continuous_outcome_name is None:
                object.__setattr__(self, "_continuous_outcome_name", dep)
                if self.bin_edges is not None:
                    self._continuous_workflow._ensure_default_bounder_number_values(dep, self.continuous_bins)
            if self._continuous_workflow._continuous_outcome_matches(dep):
                object.__setattr__(
                    self,
                    "_continuous_estimand",
                    {"kind": "ate", "ind": ind, "dep": dep, "cond": cond},
                )
                object.__setattr__(self._default_bounder, "estimand", None)
                self._replay_workflow._record_operation("set_ate", args, kwargs)
                return None

        out = self._default_bounder.set_ate(*args, **kwargs)
        self._replay_workflow._record_operation("set_ate", args, kwargs)
        return out

    def add_assumption(self, *args, **kwargs):
        out = self._default_bounder.add_assumption(*args, **kwargs)
        self._replay_workflow._record_operation("add_assumption", args, kwargs)
        return out

    def add_constraint(self, *args, **kwargs):
        out = self._default_bounder.add_constraint(*args, **kwargs)
        self._replay_workflow._record_operation("add_constraint", args, kwargs)
        return out

    def set_p_to_zero(self, *args, **kwargs):
        out = self._default_bounder.set_p_to_zero(*args, **kwargs)
        self._replay_workflow._record_operation("set_p_to_zero", args, kwargs)
        return out

    def load_data(self, *args, **kwargs):
        sig = inspect.signature(self._default_bounder.load_data)
        bound = sig.bind_partial(*args, **kwargs)
        bound.apply_defaults()
        call_kwargs = deepcopy(bound.arguments)
        if self.continuous_outcome:
            workflow = self._continuous_workflow
            call_kwargs["raw"], call_kwargs["summary"] = workflow._prepare_continuous_loaded_data(
                raw=call_kwargs.get("raw"),
                summary=call_kwargs.get("summary"),
            )
        # A rejected table must not become part of a later replay.
        previous = len(self._operation_log)
        self._replay_workflow._record_load_data_operation(tuple(), call_kwargs)
        try:
            return self._default_bounder.load_data(**call_kwargs)
        except Exception:
            del self._operation_log[previous:]
            raise

    def load_data_do(self, *args, **kwargs):
        return self._default_bounder.load_data_do(*args, **kwargs)

    def load_data_kl(self, *args, **kwargs):
        return self._default_bounder.load_data_kl(*args, **kwargs)

    def load_data_gaussian(self, *args, **kwargs):
        return self._default_bounder.load_data_gaussian(*args, **kwargs)

    def read_data(self, *args, **kwargs):
        """Record observations or interventions (do='A=0,B=1' or do=['A','B']).

        With external covariates, use adjustment="gcomp" for model-based
        standardization. An optional estimator implements fit and predict_proba.
        The default selects frequencies or joint logit from covariate support.
        Use adjustment="empirical" to always keep observed strata separate.
        """
        data_kwargs = self._replay_workflow._normalize_read_data_args(args, kwargs)
        if data_kwargs["adjustment"] not in ("auto", "empirical", "gcomp"):
            raise ValueError("adjustment must be auto, empirical or gcomp")
        if data_kwargs["adjustment"] != "gcomp" and (
                data_kwargs["estimator"] is not None or data_kwargs["factorization"] != "joint"):
            raise ValueError("estimator and factorization require adjustment='gcomp'")
        raw = data_kwargs["raw"]
        if raw is None:
            raise Exception("Data was not introduced!")
        datam = deepcopy(raw) if isinstance(raw, pd.DataFrame) else pd.read_csv(raw)
        from .workflows.adjustment import select_adjustment
        selected, reason = select_adjustment(self, datam, data_kwargs)
        data_kwargs["adjustment"] = selected
        if selected == "gcomp":
            from .workflows.gcomp import validate_data
            validate_data(self, datam, data_kwargs)
            data_kwargs["raw"] = datam
        if data_kwargs["do"]:
            from .data_utils import normalize_raw_do
            if self.continuous_outcome or data_kwargs["cond"] or data_kwargs["covariates"]:
                raise ValueError("Interventions require unconditional discrete data")
            datam, data_kwargs["do"] = normalize_raw_do(
                datam, data_kwargs["do"], self._default_bounder.number_values)
            data_kwargs["raw"] = datam
        if self.continuous_outcome:
            datam, _ = self._continuous_workflow._prepare_continuous_loaded_data(raw=datam, summary=None)
            data_kwargs["raw"] = datam
        self._replay_workflow._record_read_data_operation(tuple(), data_kwargs)
        if not self._is_replaying and reason:
            self._operation_log[-1]["adjustment_reason"] = reason
        covariates = data_kwargs["covariates"]
        cond = list(data_kwargs["cond"])
        categorical = bool(data_kwargs["categorical"])
        model = data_kwargs["model"]
        nk = int(data_kwargs["nk"])

        object.__setattr__(self, "covariates", covariates)
        object.__setattr__(self, "inference", bool(data_kwargs["inference"]))
        object.__setattr__(self, "categorical", categorical)
        object.__setattr__(self, "main_model", None)
        object.__setattr__(self, "_used_discrete_covariate_path", False)
        object.__setattr__(self, "_covariate_support_size", None)
        object.__setattr__(self, "_has_covariates", covariates is not None and len(covariates) > 0)

        if covariates is not None and len(covariates) > 0:
            if len(cond) > 0:
                raise Exception(
                    "Conditional data is not supported in read_data when covariates are introduced."
                )
            if not categorical:
                use_empirical, support_size = self._inference_workflow._use_empirical_covariate_path(
                    datam, covariates, nk)
                object.__setattr__(self, "_covariate_support_size", support_size)
                if use_empirical:
                    categorical = True
                    object.__setattr__(self, "categorical", True)
                    object.__setattr__(self, "_used_discrete_covariate_path", True)
            if not categorical:
                x = datam[covariates].to_numpy().reshape((-1, len(covariates)))
                from .optional import require_optional
                sm = require_optional('statsmodels.api', 'inference')
                x = sm.add_constant(x)
                y = datam.drop(columns=covariates).astype(str).agg("_".join, axis=1)
                y, _ = pd.factorize(y)
                if model is None:
                    model = sm.MNLogit(y, x)
                    object.__setattr__(self, "main_model", model.fit())
                else:
                    object.__setattr__(self, "main_model", model)

        object.__setattr__(
            self,
            "_read_data_state",
            {
                "raw": datam,
                "do": data_kwargs["do"],
                "covariates": covariates,
                "inference": bool(data_kwargs["inference"]),
                "cond": cond,
                "categorical": categorical,
                "model": model,
                "nsamples": int(data_kwargs["nsamples"]),
                "nk": nk,
            },
        )
        return None

    def solve_discrete_outcome_thresholds(
        self,
        ind,
        dep,
        thresholds=None,
        direction="geq",
        **solve_kwargs,
    ):
        return self._continuous_workflow.solve_discrete_outcome_thresholds(ind, dep, thresholds, direction, **solve_kwargs)

    def write_program(self, *args, **kwargs):
        return self._default_bounder.write_program(*args, **kwargs)

    def solve(self, *args, **kwargs):
        source = next((step for step in self._operation_log
                       if step["method"] == "read_data" and step["kwargs"].get("covariates")), None)
        if source is None:
            return self._dispatch_solve(*args, **kwargs)
        selected = source["kwargs"]["adjustment"]
        reason = source.get("adjustment_reason", "Explicit user selection.")
        if kwargs.get("verbose_result", True):
            print(f"Covariate adjustment ({selected}). {reason}", flush=True)
        result = self._dispatch_solve(*args, **kwargs)
        result["adjustment"] = selected
        result["adjustment_reason"] = reason
        return result

    def _dispatch_solve(self, *args, **kwargs):
        if any(step["kwargs"].get("adjustment") == "gcomp"
               for step in self._operation_log if step["method"] == "read_data"):
            from .workflows.gcomp import solve_gcomp
            return solve_gcomp(self, *args, **kwargs)
        if "experimental_pooling" in kwargs:
            raise ValueError("experimental_pooling requires adjustment='gcomp'")
        if (self._has_covariates and not self.continuous_outcome and not self._bounders
                and kwargs.get("ci_method") != "kl_subsampling"):
            from .workflows.stratified import solve_adjusted
            return solve_adjusted(self, args, kwargs)
        fixed_strata = (self._has_covariates and self.continuous_outcome and self.bin_edges is not None
                        and self.continuous_method in ("joint", "ymax_ymin"))
        if ("covariate_support" in kwargs or "crossfit" in kwargs
                or ("covariate_target" in kwargs and not fixed_strata)):
            raise ValueError("These options require discrete stratified data")
        return self._solve(*args, **kwargs)

    def _solve(self, *args, **kwargs):
        """Route explicit inference requests before choosing the point solver."""
        ci = kwargs.get("ci", False)
        method = kwargs.get("ci_method", "auto")
        if ci and method in ("projection", "kl_subsampling"):
            if self.continuous_outcome:
                from .exceptions import UnsupportedModelError
                raise UnsupportedModelError("Continuous outcomes do not support projection or KL subsampling")
            if method == "projection":
                from .workflows.projection import solve_projection
                return solve_projection(self, *args, **kwargs)
            from .workflows.kl_subsampling import solve_kl_subsampling
            return solve_kl_subsampling(self, *args, **kwargs)

        if self._bounders:
            return self.solve_bounders(*args, **kwargs)
        if self.continuous_outcome:
            result = self._continuous_workflow._solve_continuous_outcome_ate(**kwargs)
        elif ci:
            return self._inference_workflow.solve_interval(*args, **kwargs)
        elif any(step["method"] == "read_data" for step in self._operation_log):
            result = self._replay_workflow.solve_point(kwargs)
        else:
            return self._default_bounder.solve(*args, **kwargs)

        if kwargs.get("verbose_result", True):
            print_point_bounds(result)
        return result

    def is_active(self, *args, **kwargs):
        return self._default_bounder.is_active(*args, **kwargs)

    def check_constraints(self, *args, **kwargs):
        return self._default_bounder.check_constraints(*args, **kwargs)

    def add_prob_constraints(self, *args, **kwargs):
        out = self._default_bounder.add_prob_constraints(*args, **kwargs)
        self._replay_workflow._record_operation("add_prob_constraints", args, kwargs)
        return out

    def add_indep_constraints(self):
        """Ensure graph-implied response independence is prepared automatically."""
        return self._default_bounder.add_indep_constraints()

"""Regression standardization for discrete causal models with baseline covariates."""

from itertools import product
import warnings

import numpy as np
import pandas as pd

from ..backends.scip_workers import WorkerGroup
from ..exceptions import UnsupportedModelError
from .directional import SUBSAMPLE_OPTIONS
from .gcomp_delta import delta, envelope
from .gcomp_models import FitFailure, predict_joint
from .iis_subsampling import usable
from .stratified import prepare_formula


def validate_data(context, raw, data):
    """G-computation uses one complete observational table and external X."""
    covariates = data["covariates"]
    if not isinstance(covariates, (tuple, list)) or not covariates:
        raise ValueError("G-computation needs a list of baseline covariates")
    covariates = data["covariates"] = list(covariates)
    if (context.continuous_outcome or data["do"] or data["cond"] or data["inference"]
            or not data["categorical"] or data["model"] is not None):
        raise UnsupportedModelError("Use one observational discrete sample with estimator= "
                                    "and request intervals in solve(ci=True)")
    base = context._default_bounder
    if (not raw.columns.is_unique or len(set(covariates)) != len(covariates)
            or set(covariates) & base.dag.V or set(raw) != base.dag.V | set(covariates)):
        raise ValueError("Supply each observed DAG variable and external covariate exactly once")
    if raw.empty or raw.isna().any().any():
        raise ValueError("G-computation requires complete rows")
    for node in base.dag.V:
        if not raw[node].isin(range(base.number_values[node])).all():
            raise ValueError(f"Invalid category in {node}")
    if data["factorization"] not in ("joint", "sequential"):
        raise ValueError("factorization must be joint or sequential")
    estimator = data["estimator"]
    if isinstance(estimator, dict):
        if data["factorization"] != "sequential" or set(estimator) != base.dag.V:
            raise ValueError("Provide one estimator per observed node for sequential regression")
    for model in estimator.values() if isinstance(estimator, dict) else [estimator]:
        if model is not None and not all(callable(getattr(model, name, None))
                                         for name in ("fit", "predict_proba")):
            raise TypeError("An estimator must implement fit and predict_proba")


def _pool_envelopes(envelopes, target, columns):
    """Average affine branches within groups before choosing either endpoint."""
    if columns:
        groups = target.groupby(columns, observed=True, sort=False).ngroup().to_numpy()
    else:
        groups = np.zeros(len(target), dtype=int)
    counts = np.bincount(groups)
    result = {"group_by": columns, "groups": len(counts)}
    for side, sign, (values, _) in zip(("lower", "upper"), (1, -1), envelopes):
        # Each row already includes arm normalization and its affine intercept.
        # Summing instead of averaging carries group size into the final mean.
        sums = np.zeros((len(counts), values.shape[1]))
        np.add.at(sums, groups, values)
        result[side] = float(sign * sums.max(axis=1).sum() / len(target))
    return result


class GComputation:
    def __init__(self, context, data, options):
        self.data = data
        self.raw = data["raw"]
        self.target = options.get("covariate_target", "population")
        if self.target not in ("fixed", "population"):
            raise ValueError("covariate_target must be fixed or population")
        self.base = context._default_bounder
        self.order = tuple(self.base.dag.order)
        self.sizes = self.base.number_values
        self.columns = tuple(c for c in self.raw if c not in data["covariates"])
        self.shape = tuple(self.sizes[c] for c in self.columns)
        self.options = options
        pooling = options.get("experimental_pooling", False)
        self.pool_by = None
        if pooling is True:
            self.pool_by = []
        elif pooling is not False:
            if (not isinstance(pooling, (list, tuple)) or not pooling
                    or any(c not in data["covariates"] for c in pooling)
                    or len(set(pooling)) != len(pooling)):
                raise ValueError(
                    "experimental_pooling expects True, False or distinct baseline covariates")
            self.pool_by = list(pooling)
        if self.pool_by is not None and options["ci"]:
            raise UnsupportedModelError("Experimental pooling supports point estimates only")
        settings = dict(options, ci_method="auto")
        if settings.get("strata_solver", "auto") == "auto":
            settings["strata_solver"] = "symbolic"
        settings.setdefault("symbolic_timeout", 300)
        self.formula = prepare_formula(context, settings)
        if self.pool_by is not None and self.formula is None:
            raise UnsupportedModelError("Experimental pooling requires a shared affine formula")
        self.parametric = data["estimator"] is None and data["factorization"] == "joint"
        self.failures = []
        # Keep the classifier's label order stable even when the symbolic
        # projection factors out a root and moves it to the first position.
        self.permutation = None
        if self.formula is not None and self.formula.columns != self.columns:
            axes = [self.columns.index(c) for c in self.formula.columns]
            self.permutation = np.arange(np.prod(self.shape)).reshape(self.shape).transpose(axes).ravel()

    def _numeric(self, p):
        # Reuse each distinct fitted table. Do not round predictions to create ties.
        tables, counts = np.unique(p, axis=0, return_counts=True)
        summary = pd.DataFrame(product(*(range(s) for s in self.shape)), columns=self.columns)
        result = {f"point {side} {kind}": 0. for side in ("lb", "ub")
                  for kind in ("primal", "dual")}
        for probabilities, count in zip(tables, counts):
            problem = self.base._copy_for_replay()
            problem.load_data(summary=summary.assign(prob=probabilities))
            out = problem.solve(verbose_result=False, **{
                k: self.options[k] for k in ("theta", "maxtime", "limits", "verbose_optimizer")
                if k in self.options})
            if not usable(out):
                raise FitFailure("Unusable fitted table. Check causal compatibility and solver limits.")
            for name in result:
                result[name] += float(out[name])*int(count)/len(p)
        return result

    def evaluate(self, frame, scores=False):
        target = self.raw if self.target == "fixed" else frame
        p, design = predict_joint(self.data, frame, target, self.columns, self.sizes,
                                  self.order, scores=scores)
        envelopes = None
        if self.formula is not None:
            ordered = p
            if self.permutation is not None:
                ordered = p[:, self.permutation]
                if design is not None:
                    # Axis permutation leaves the all-zero baseline at index 0.
                    x, influence = design
                    blocks = influence.reshape(len(x), -1, x.shape[1])
                    design = x, blocks[:, self.permutation[1:]-1].reshape(len(x), -1)
            envelopes = envelope(self.formula, ordered)
        if envelopes is None and self.pool_by is not None:
            raise UnsupportedModelError(
                "Experimental pooling requires positive predicted arm probabilities")
        if envelopes is None:
            result = self._numeric(p)
        else:
            result = {f"point {side} {kind}": float(sign*values.max(axis=1).mean())
                      for (values, _), side, sign in zip(envelopes, ("lb", "ub"), (1, -1))
                      for kind in ("primal", "dual")}
        if self.pool_by is not None:
            result["experimental_pooling"] = _pool_envelopes(envelopes, target, self.pool_by)
        result.update({"adjustment": "gcomp", "factorization": self.data["factorization"],
                       "sample size n": len(frame), "covariate_target": self.target,
                       "strata_solver": "symbolic" if envelopes is not None else "numeric",
                       "minimum_cell_probability": float(p.min()),
                       "estimator": ("multinomial_logit" if self.data["estimator"] is None
                                     else "custom"),
                       "cell_order": list(self.columns)})
        if scores and envelopes is not None and design is not None:
            result.update(delta(envelopes, ordered, design, self.formula,
                                self.target, self.options))
        return result

    def replicate(self, context, options):
        sample = context._subsample_rows(
            self.raw, options["subsample_rate"], options["subsample_size"],
            random_state=options["rep_seed"]).reset_index(drop=True)
        try:
            result = self.evaluate(sample)
        except FitFailure as exc:
            self.failures.append({"seed": options["rep_seed"], "reason": str(exc)})
            result = {"point lb dual": np.nan, "point ub dual": np.nan}
        return result, len(self.raw), len(sample), sample if options["return_subsample_df"] else None


def solve_gcomp(context, *, ci=False, ci_method="auto", **options):
    """Standardize over observed rows. Never treat fitted probabilities as data."""
    sources = [s for s in context._operation_log if s["method"] in ("read_data", "load_data")]
    if len(sources) != 1 or context._bounders:
        raise UnsupportedModelError("G-computation requires exactly one observational data source")
    base = context._default_bounder
    if base.estimand is None:
        raise ValueError("Set an estimand before solving")
    if base._has_denominator or getattr(base.estimand, "_product", False):
        raise UnsupportedModelError("G-computation requires an additive unconditional estimand")
    if options.get("return_dgps") or options.get("crossfit") or "covariate_support" in options:
        raise UnsupportedModelError(
            "G-computation does not support DGP export, crossfit or support tables")
    if ci_method not in ("auto", "delta", "directional_delta", "recentered_subsampling"):
        raise UnsupportedModelError("G-computation supports delta or recentered subsampling")
    explicit = ci_method in ("delta", "directional_delta")
    if explicit and SUBSAMPLE_OPTIONS.intersection(options):
        raise ValueError("Subsampling options conflict with delta inference")
    if options.get("failure_policy", "conservative") not in ("conservative", "discard"):
        raise UnsupportedModelError("Regression refits do not support IIS relaxation")
    options.update(ci=ci, ci_method=ci_method)
    plan = GComputation(context, sources[0]["kwargs"], options)
    scores = (ci and plan.parametric and plan.formula is not None
              and ci_method != "recentered_subsampling" and not SUBSAMPLE_OPTIONS.intersection(options))
    if explicit and not scores:
        raise UnsupportedModelError("Delta inference requires built-in joint logit and affine bounds")
    verbose = options.get("verbose_result", True)
    with WorkerGroup():
        if ci and plan.formula is None:
            draws = int(options.get("nsamples", 1000))
            warnings.warn(
                f"Numerical g-computation can be slow. Each of {draws:,} subsamples "
                "requires a regression refit and two SCIP optimizations per distinct "
                "fitted probability table. Use progress=True to track completed draws.",
                UserWarning, stacklevel=3)
        if verbose and plan.formula is None:
            print("Using numerical bounds for distinct fitted probability tables.", flush=True)
        plan.point = plan.evaluate(plan.raw, scores)
        if ci and "ci method" not in plan.point:
            if explicit:
                raise UnsupportedModelError("No supported differentiable regression fit")
            if not plan.parametric:
                warnings.warn("Refitting a custom or sequential estimator requires a valid "
                              "root-n approximation. Coverage is not guaranteed.", stacklevel=3)
            settings = dict(options, ci_method="recentered_subsampling", _gcomp=plan)
            settings.setdefault("failure_policy", "conservative")
            result = context._solve_with_subsampling_ci(**settings)
            result["refit_failures"] = sorted(plan.failures, key=lambda x: x["seed"])
            return result
        if verbose:
            print(f"G-computation bounds [{plan.point['point lb dual']}, "
                  f"{plan.point['point ub dual']}]")
            if plan.pool_by is not None:
                pooled = plan.point["experimental_pooling"]
                print(f"Experimental pooled bounds [{pooled['lower']}, {pooled['upper']}] "
                      f"across {pooled['groups']} group(s)")
            if ci:
                print(f"Inference uses {plan.point['ci method']}. "
                      f"{plan.point['inference']['coverage_note']}")
        return plan.point

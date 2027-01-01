"""InferenceWorkflow: algorithms operating on an explicit owning problem."""
from contextvars import copy_context
from concurrent.futures import ThreadPoolExecutor, as_completed
import warnings
import numpy as np
import pandas as pd
from ..results import print_point_bounds
from .iis_subsampling import DECLARATIONS, retry_bounds, usable
from .subsampling import print_subsampling_info, recentered_scale, subsampling_info


class InferenceWorkflow:
    def __init__(self, problem):
        self.problem = problem

    def _is_discrete_covariate(self, series):
        if (
            pd.api.types.is_bool_dtype(series)
            or pd.api.types.is_integer_dtype(series)
            or pd.api.types.is_categorical_dtype(series)
            or pd.api.types.is_object_dtype(series)
        ):
            return True
        if pd.api.types.is_float_dtype(series):
            vals = series.dropna().to_numpy()
            if vals.size == 0:
                return True
            return np.all(np.isclose(vals, np.round(vals)))
        return False

    def _use_empirical_covariate_path(self, datam, covariates, nk):
        cov_df = datam[covariates]
        is_discrete = all(self._is_discrete_covariate(cov_df[col]) for col in covariates)
        support_size = int(cov_df.drop_duplicates().shape[0])
        use_empirical = is_discrete and support_size <= int(nk)
        return use_empirical, support_size

    def _subsample_rows(self, df, subsample_rate, subsample_size, random_state=None):
        m = self._resolve_subsample_size(len(df), subsample_rate, subsample_size)
        return df.sample(n=m, replace=False, random_state=random_state)

    def _resolve_subsample_size(self, n, subsample_rate, subsample_size):
        n = int(n)
        if n == 0:
            raise ValueError("Cannot subsample empty dataset.")
        if subsample_size is None:
            return min(n, max(1, int(np.floor(n ** subsample_rate))))
        return min(n, int(subsample_size))

    def _allocate_strata_counts(self, counts, m):
        counts = np.asarray(counts, dtype=int)
        n = int(counts.sum())
        if n == 0:
            raise ValueError("Cannot allocate subsamples over empty strata.")
        if m >= n:
            return counts.copy()

        weights = counts / n
        raw = m * weights
        alloc = np.floor(raw).astype(int)

        # Retain at least one observation from each nonempty stratum.
        alloc[(alloc == 0) & (counts > 0)] = 1

        alloc = np.minimum(alloc, counts)
        total = int(alloc.sum())

        if total > m:
            excess = total - m
            removable = np.argsort(-(alloc - 1))
            for idx in removable:
                if excess == 0:
                    break
                drop = min(excess, max(0, alloc[idx] - 1))
                alloc[idx] -= drop
                excess -= drop
        elif total < m:
            deficit = m - total
            room = counts - alloc
            add_order = np.argsort(-(raw - np.floor(raw)))
            while deficit > 0 and np.any(room > 0):
                progressed = False
                for idx in add_order:
                    if room[idx] <= 0 or deficit == 0:
                        continue
                    alloc[idx] += 1
                    room[idx] -= 1
                    deficit -= 1
                    progressed = True
                    if deficit == 0:
                        break
                if not progressed:
                    break
        return alloc

    def _subsample_rows_stratified(
        self,
        df,
        covariates,
        subsample_rate,
        subsample_size,
        random_state=None,
    ):
        context = self.problem
        if covariates is None or len(covariates) == 0:
            return context._subsample_rows(df, subsample_rate, subsample_size, random_state=random_state)

        n = int(df.shape[0])
        m = context._resolve_subsample_size(n, subsample_rate, subsample_size)
        if m >= n:
            return df.sample(n=n, replace=False, random_state=random_state)

        grouped = list(df.groupby(covariates, sort=False, dropna=False, observed=True))
        counts = np.array([g.shape[0] for _, g in grouped], dtype=int)
        alloc = context._allocate_strata_counts(counts, m)

        rng = np.random.default_rng(random_state)
        chunks = []
        for (_, g), take in zip(grouped, alloc):
            if take <= 0:
                continue
            seed = int(rng.integers(0, 2**32 - 1))
            chunks.append(g.sample(n=int(take), replace=False, random_state=seed))
        if len(chunks) == 0:
            raise RuntimeError("Stratified subsampling produced no rows.")
        return pd.concat(chunks, axis=0).sample(frac=1, random_state=int(rng.integers(0, 2**32 - 1)))

    def _run_subsampling_replication(
        self,
        replay_context,
        rep_seed,
        maxtime,
        theta,
        verbose_optimizer,
        limits,
        subsample_rate,
        subsample_size,
        return_subsample_df=False,
    ):
        context = self.problem
        options = dict(
            maxtime=maxtime, theta=theta, verbose_optimizer=verbose_optimizer,
            limits=limits, subsample=True, subsample_rate=subsample_rate,
            subsample_size=subsample_size, rep_seed=int(rep_seed),
            return_subsample_df=return_subsample_df,
        )
        gcomp = replay_context.get("gcomp")
        if gcomp is not None:
            res, rep_n_total, rep_m_total, rep_subsample_df = gcomp.replicate(context, options)
        else:
            res, rep_n_total, rep_m_total, rep_subsample_df = context._solve_from_operation_log(
                replay_context=replay_context, **options)
        if "iis_reports" in replay_context and not usable(res):
            reports = []
            declarations = [step for step in context._operation_log
                            if step["method"] in DECLARATIONS]
            if declarations:
                def retry(bounder, stratum=None):
                    report = {"dropped": [], "conflicts": []}
                    if stratum is not None:
                        report["stratum"] = stratum
                    reports.append(report)
                    return retry_bounds(bounder, declarations, limits, maxtime, report)

                # Restart from the same RNG seed, without cached exclusions.
                clean = context._replay_workflow._prepare_replay_context(exclude=DECLARATIONS)
                clean["retry"] = retry
                clean["covariate_target"] = replay_context.get("covariate_target", "fixed")
                res, _, _, _ = context._solve_from_operation_log(replay_context=clean, **options)
            replay_context["iis_reports"].append({
                "seed": int(rep_seed), "resolved": usable(res), "solves": reports,
            })
        out = (
            float(res["point lb dual"]),
            float(res["point ub dual"]),
            rep_n_total,
            rep_m_total,
        )
        if return_subsample_df:
            return out + (rep_subsample_df,)
        return out

    def _solve_covariate_read_data_by_strata(
        self,
        base_bounder,
        raw_df,
        covariates,
        cond,
        maxtime,
        theta,
        verbose_optimizer,
        limits,
        return_dgps=False,
        retry=None,
        population_df=None,
        formula=None,
    ):
        """Average separable bounds with fixed full-data stratum shares."""
        if getattr(base_bounder, "_has_denominator", False):
            from ..exceptions import UnsupportedModelError
            raise UnsupportedModelError(
                "Stratified adjustment cannot average conditional or ratio bounds "
                "to obtain a marginal ratio."
            )
        if raw_df is None or raw_df.shape[0] == 0:
            raise ValueError("Covariate read_data requires non-empty raw data.")
        if covariates is None or len(covariates) == 0:
            raise ValueError("covariates must be non-empty in covariate solve path.")

        point_lb_dual = 0.0
        point_ub_dual = 0.0
        point_lb_primal = 0.0
        point_ub_primal = 0.0
        dgps = None
        if return_dgps:
            dgps = {
                "lower": {"status": "aggregated", "strata": []},
                "upper": {"status": "aggregated", "strata": []},
            }

        # Minimum allocations and rounding change sample shares, especially
        # for rare strata. The target distribution must stay fixed in a draw.
        grouping = dict(sort=False, dropna=False, observed=True)
        if population_df is None:
            population_df = raw_df
        groups = raw_df.groupby(covariates, **grouping)
        counts = groups.size()
        if population_df is not raw_df:
            population = population_df.groupby(covariates, **grouping).size()
            counts = population.reindex(counts.index)
            if counts.isna().any() or len(counts) != len(population):
                raise ValueError("Stratified sample must preserve the full support")
        weights = counts.to_numpy(dtype=float) / len(population_df)
        failed = []
        valid = np.zeros(len(weights), dtype=bool)
        if formula is not None and retry is None and not return_dgps:
            endpoints, valid = formula.evaluate(raw_df, groups)
            lower, upper = weights[valid] @ endpoints[valid]
            point_lb_primal = point_lb_dual = float(lower)
            point_ub_primal = point_ub_dual = float(upper)
        for index, (_, gdf) in enumerate(groups if not valid.all() else ()):
            if valid[index]:
                continue
            w = weights[index]
            strata_bounder = base_bounder._copy_for_replay()
            strata_bounder.load_data(raw=gdf.drop(columns=covariates).reset_index(drop=True), cond=cond)
            if retry is not None:
                stratum = {col: gdf.iloc[0][col] for col in covariates}
                out = retry(strata_bounder, stratum)
            else:
                out = strata_bounder.solve(
                    ci=False,
                    maxtime=maxtime,
                    theta=theta,
                    verbose_optimizer=verbose_optimizer,
                    verbose_result=False,
                    limits=limits,
                    return_dgps=return_dgps,
                )
            if not usable(out):
                failed.append({col: gdf[col].iloc[0] for col in covariates})
            point_lb_dual += float(out["point lb dual"]) * w
            point_ub_dual += float(out["point ub dual"]) * w
            point_lb_primal += float(out["point lb primal"]) * w
            point_ub_primal += float(out["point ub primal"]) * w
            if return_dgps:
                covariate_values = {
                    col: gdf.iloc[0][col]
                    for col in covariates
                }
                dgps["lower"]["strata"].append(
                    {
                        "covariates": covariate_values,
                        "weight": w,
                        "dgps": out["dgps"]["lower"],
                    }
                )
                dgps["upper"]["strata"].append(
                    {
                        "covariates": covariate_values,
                        "weight": w,
                        "dgps": out["dgps"]["upper"],
                    }
                )

        result = {
            "point lb dual": point_lb_dual,
            "point ub dual": point_ub_dual,
            "point lb primal": point_lb_primal,
            "point ub primal": point_ub_primal,
        }
        if failed:
            # A crossed pair in one group could otherwise be masked by width
            # in another. Never drop that group or renormalize the rest.
            for name in result:
                result[name] = float("nan")
            result["failed_strata"] = failed
        result["strata"] = {"symbolic": int(valid.sum()), "numeric": int((~valid).sum())}
        if return_dgps:
            result["dgps"] = dgps
        return result

    def solve_interval(self, *args, **options):
        """Try the requested symbolic procedure, allowing fallback only in auto mode."""
        from ..exceptions import UnsupportedModelError
        from .directional import SUBSAMPLE_OPTIONS, try_directional

        method = options.get("ci_method", "auto")
        if method not in ("auto", "directional_delta", "vertex_delta"):
            return self.problem._solve_with_subsampling_ci(*args, **options)
        if args:
            raise ValueError("Use keyword arguments when ci=True in causalProblem.solve().")
        if SUBSAMPLE_OPTIONS.intersection(options):
            if method != "auto":
                raise ValueError(f"Subsampling options conflict with {method}")
        else:
            result, reason = try_directional(self.problem, options)
            if result is not None:
                return result
            if method != "auto":
                raise UnsupportedModelError(reason)
            options["_symbolic_fallback"] = reason
            if options.get("verbose_result", True):
                print(f"{reason}. Using numerical subsampling.", flush=True)
        options.pop("ci_method", None)
        return self.problem._solve_with_subsampling_ci(**options)

    def _solve_with_subsampling_ci(self, *args, **kwargs):
        context = self.problem
        if len(args) > 0:
            raise ValueError("Use keyword arguments when ci=True in causalProblem.solve().")

        policy = kwargs.pop("failure_policy", "iis")
        if policy not in ("iis", "discard", "conservative"):
            raise ValueError("failure_policy must be 'iis', 'conservative' or 'discard'")
        nsamples = int(kwargs.pop("nsamples", 1000))
        progress = bool(kwargs.pop("progress", False))
        return_rep_seeds = bool(kwargs.pop("return_rep_seeds", False))
        return_subsample_dfs = bool(kwargs.pop("return_subsample_dfs", False))
        rep_seeds = kwargs.pop("rep_seeds", None)
        maxtime = kwargs.get("maxtime", None)
        theta = kwargs.get("theta", 0.01)
        verbose_optimizer = kwargs.get("verbose_optimizer", False)
        verbose_result = kwargs.get("verbose_result", True)
        limits = kwargs.get("limits", [None, None])
        subsample_rate = float(kwargs.pop("subsample_rate", 0.7))
        subsample_size = kwargs.pop("subsample_size", None)
        ci_workers = int(kwargs.pop("ci_workers", kwargs.pop("executions", 1)))
        if ci_workers < 1:
            raise ValueError("ci_workers must be >= 1")
        correct = kwargs.pop("finite_population_correction", True)
        if not isinstance(correct, (bool, np.bool_)):
            raise ValueError("finite_population_correction must be a boolean")
        ci_method = kwargs.pop("ci_method", "recentered_subsampling")
        if ci_method != "recentered_subsampling":
            raise ValueError(
                "Unsupported ci_method. Choose 'auto', 'directional_delta', 'vertex_delta', "
                "'recentered_subsampling', 'kl_subsampling' or 'projection'."
            )
        gcomp = kwargs.pop("_gcomp", None)
        if gcomp is None:
            replay_context = context._prepare_replay_context()
        else:
            replay_context = {"gcomp": gcomp, "replay_steps": []}
            n = len(gcomp.raw)
            b = context._resolve_subsample_size(n, subsample_rate, subsample_size)
            recentered_scale(n, b, finite_population_correction=correct)
        replay_context["formula"] = kwargs.get("_strata_formula")
        target = kwargs.get("covariate_target", "fixed")
        replay_context["covariate_target"] = target
        support = None
        # Reject degenerate draws before starting potentially expensive solves.
        for step in replay_context["replay_steps"]:
            if step["method"] not in {"read_data", "load_data"}:
                continue
            raw = step["kwargs"].get("raw")
            if raw is None:
                continue
            n = len(raw)
            b = context._resolve_subsample_size(n, subsample_rate, subsample_size)
            covariates = step["kwargs"].get("covariates")
            if step["method"] == "read_data" and covariates:
                counts = raw.groupby(covariates, observed=True, sort=False,
                                     dropna=False).size().to_numpy()
                support = dict(groups=len(counts), minimum=int(counts.min()),
                               singletons=int((counts == 1).sum()))
                if target == "fixed":
                    allocation = context._allocate_strata_counts(counts, b)
                    support["groups_without_variation"] = int((allocation == counts).sum())
                    support["one_row_draws"] = int((allocation == 1).sum())
                    if np.all(allocation == counts):
                        raise ValueError(
                            "Preserving all strata leaves no subsampling variation. "
                            "Use ci_method='projection' for sparse groups.")
                else:
                    support["expected_below_two"] = int((counts * b / n < 2).sum())
            recentered_scale(n, b, finite_population_correction=correct)

        if gcomp is not None:
            point_result = gcomp.point
        else:
            point_result, _, _, _ = context._solve_from_operation_log(
                replay_context=replay_context,
                maxtime=maxtime,
                theta=theta,
                verbose_optimizer=verbose_optimizer,
                limits=limits,
                subsample=False,
                subsample_rate=subsample_rate,
                subsample_size=subsample_size,
                rep_seed=0,
            )
        if verbose_result:
            print_point_bounds(point_result)

        if len(context._operation_log) == 0:
            raise ValueError("No recorded operations available for subsampling CI.")

        if not usable(point_result):
            failed = point_result.get("failed_strata", [])
            detail = (f" Failed strata ({len(failed)}): {failed[:5]}. "
                      "Consider ci_method='projection'." if failed else "")
            raise RuntimeError("Full sample has no usable bounds. No assumptions were relaxed." + detail)
        reports = []
        if policy == "iis":
            replay_context["iis_reports"] = reports
        if nsamples < 1:
            raise ValueError("nsamples must be positive")
        info = subsampling_info(ci_method, correct, policy, nsamples)
        if gcomp is not None:
            info.update(adjustment="gcomp", covariate_target=gcomp.target,
                        refit=True, alternatives=[], documentation="docs/gcomp.md")
            info["assumptions"].append("The fitted estimator must admit root-n inference.")
            info["coverage_note"] += " Each draw refits the probability model."
        elif context._has_covariates:
            info["covariate_weights"] = ("fixed_full_sample" if target == "fixed"
                                         else "resampled_rows")
            info["covariate_target"] = target
            info["support"] = support
            if support and (support["singletons"] or support.get("one_row_draws")
                            or support.get("expected_below_two")):
                warnings.warn(
                    "Sparse covariate groups can distort subsampling intervals. "
                    "See result['inference']['support'] and consider ci_method='projection'.",
                    UserWarning, stacklevel=4)
            info["alternatives"] = [info["alternatives"][0]]
            info["documentation"] = "docs/discrete-adjustment.md"
            info["assumptions"].append(
                "Covariate shares are held fixed at full-sample values." if target == "fixed"
                else "Whole rows are subsampled, including covariates and their shares.")
            info["coverage_note"] += (
                " Optimizing noisy conditional probabilities can narrow plug-in bounds. "
                "Use simultaneous projection for sparse or near-tied groups.")
        if "_symbolic_fallback" in kwargs:
            info["symbolic_fallback"] = kwargs["_symbolic_fallback"]
        if verbose_result:
            print_subsampling_info(info)

        lb_samples, ub_samples = [], []
        subsample_dfs = []
        n_eff_total = 0
        m_eff_total = 0
        progress_step = max(1, nsamples // 10) if nsamples > 0 else 1

        def _maybe_report_progress(done):
            if not progress:
                return
            if done == nsamples or done % progress_step == 0:
                pct = int(round(100 * done / nsamples)) if nsamples > 0 else 100
                print(f"CI subsampling {done}/{nsamples} ({pct}%)", flush=True)

        if rep_seeds is None:
            rep_seeds = np.random.default_rng(kwargs.get("seed")).integers(0, 2**32 - 1, size=nsamples)
        else:
            rep_seeds = np.asarray(rep_seeds, dtype=np.int64)
            if rep_seeds.ndim != 1:
                raise ValueError("rep_seeds must be a one-dimensional array-like.")
            if rep_seeds.size != nsamples:
                raise ValueError("rep_seeds length must match nsamples.")

        if ci_workers == 1:
            for idx, rep_seed in enumerate(rep_seeds, start=1):
                out = context._run_subsampling_replication(
                    replay_context=replay_context,
                    rep_seed=rep_seed,
                    maxtime=maxtime,
                    theta=theta,
                    verbose_optimizer=False,
                    limits=limits,
                    subsample_rate=subsample_rate,
                    subsample_size=subsample_size,
                    return_subsample_df=return_subsample_dfs,
                )
                if return_subsample_dfs:
                    lb, ub, rep_n_total, rep_m_total, rep_subsample_df = out
                else:
                    lb, ub, rep_n_total, rep_m_total = out
                    rep_subsample_df = None
                if n_eff_total == 0 and rep_n_total > 0:
                    n_eff_total = rep_n_total
                    m_eff_total = rep_m_total
                lb_samples.append(lb)
                ub_samples.append(ub)
                if return_subsample_dfs:
                    subsample_dfs.append(rep_subsample_df)
                _maybe_report_progress(idx)
        else:
            with ThreadPoolExecutor(max_workers=ci_workers) as ex:
                futures = [
                    ex.submit(
                        copy_context().run, context._run_subsampling_replication,
                        replay_context,
                        rep_seed=rep_seed,
                        maxtime=maxtime,
                        theta=theta,
                        verbose_optimizer=False,
                        limits=limits,
                        subsample_rate=subsample_rate,
                        subsample_size=subsample_size,
                        return_subsample_df=return_subsample_dfs,
                    )
                    for rep_seed in rep_seeds
                ]
                completed = 0
                for fut in as_completed(futures):
                    out = fut.result()
                    if return_subsample_dfs:
                        lb, ub, rep_n_total, rep_m_total, rep_subsample_df = out
                    else:
                        lb, ub, rep_n_total, rep_m_total = out
                        rep_subsample_df = None
                    if n_eff_total == 0 and rep_n_total > 0:
                        n_eff_total = rep_n_total
                        m_eff_total = rep_m_total
                    lb_samples.append(lb)
                    ub_samples.append(ub)
                    if return_subsample_dfs:
                        subsample_dfs.append(rep_subsample_df)
                    completed += 1
                    _maybe_report_progress(completed)

        lb_arr = np.asarray(lb_samples, dtype=float)
        ub_arr = np.asarray(ub_samples, dtype=float)
        valid = np.isfinite(lb_arr) & np.isfinite(ub_arr) & (lb_arr <= ub_arr + 1e-7)
        unresolved = int((~valid).sum())
        if not valid.any() and policy == "discard":
            raise RuntimeError("All subsampling CI replications returned NaN.")
        lb_arr = lb_arr[valid]
        ub_arr = ub_arr[valid]

        if n_eff_total <= 0 or m_eff_total <= 0:
            raise ValueError(
                "recentered_subsampling requires raw row-level data loaded via "
                "read_data(raw=...) or load_data(raw=...)."
            )
        theta_n_lb = float(point_result["point lb dual"])
        theta_n_ub = float(point_result["point ub dual"])
        # Use realized row counts, including any stratified allocation rounding.
        scale = recentered_scale(n_eff_total, m_eff_total, finite_population_correction=correct)
        t_lb = scale * (lb_arr - theta_n_lb)
        t_ub = scale * (ub_arr - theta_n_ub)
        sqrt_n = np.sqrt(n_eff_total)

        def inward_tail(errors, percent):
            if policy != "discard" and unresolved:
                # Missing draws occupy the largest ranks, including at ties.
                rank = nsamples - nsamples * percent // 1000
                if rank > len(errors):
                    return np.inf
                return np.partition(errors, rank - 1)[rank - 1]
            return np.quantile(errors, 1 - percent / 1000)

        span = getattr(context._default_bounder, "_ate_span", None)
        if span is None:
            span = np.inf
        ci_out = {}
        for tail, low, high in ((25, "2.5%", "97.5%"), (10, "1%", "99%")):
            lower = theta_n_lb - inward_tail(t_lb, tail) / sqrt_n
            upper = theta_n_ub + inward_tail(-t_ub, tail) / sqrt_n
            if np.isneginf(lower):
                lower = limits[0] if limits[0] is not None else -span
            if np.isposinf(upper):
                upper = limits[1] if limits[1] is not None else span
            ci_out[f"{low} lb bounds"] = float(lower)
            ci_out[f"{high} ub bounds"] = float(upper)
        ci_out["failure_policy"] = policy
        ci_out["unresolved_draws"] = unresolved
        ci_out["fallback_draws"] = sum(
            r["resolved"] and any(s["dropped"] for s in r["solves"]) for r in reports)
        ci_out["iis_diagnostics"] = sorted(reports, key=lambda r: r["seed"])
        ci_out["assumption_order"] = [step["method"] for step in context._operation_log
                                      if step["method"] in DECLARATIONS]
        ci_out["inference"] = info
        messages = []
        if ci_out["fallback_draws"]:
            messages.append(
                f"{ci_out['fallback_draws']:,} of {nsamples:,} subsamples used relaxed assumptions."
            )
        if unresolved:
            action = ("counted against both confidence tails" if policy != "discard"
                      else "discarded from the interval calculation")
            messages.append(f"{unresolved:,} of {nsamples:,} subsamples failed and were {action}.")
        if messages:
            if policy == "iis":
                messages.append("See result['iis_diagnostics'] for details.")
            warnings.warn(" ".join(messages), UserWarning, stacklevel=4)
        ci_out["ci method"] = ci_method
        ci_out["ci workers"] = ci_workers
        ci_out["finite population correction"] = bool(correct)
        ci_out["sample size n"] = int(n_eff_total)
        ci_out["subsample size b"] = int(m_eff_total)
        ci_out["subsampling multiplier"] = float(scale / sqrt_n)
        if return_rep_seeds:
            ci_out["subsample rep seeds"] = rep_seeds.astype(int).tolist()
        if return_subsample_dfs:
            ci_out["subsample raw dfs"] = subsample_dfs
        return {**point_result, **ci_out}

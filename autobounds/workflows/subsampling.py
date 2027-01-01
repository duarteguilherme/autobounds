"""Scaling for recentered subsampling without replacement."""
from math import sqrt


def recentered_scale(n, b, *, finite_population_correction=True):
    """Scale a centered subsample estimate before taking root quantiles.

    For a simple random subsample the conditional variance of its mean
    about the full mean is (1 - b/n) * s² / b, with s² using n - 1.
    Undo that shrinkage. For nonlinear bounds this is a scale adjustment,
    not a finite-sample confidence guarantee.
    """
    if not 0 < b <= n:
        raise ValueError("Subsample size must be positive and at most the sample size.")
    if not finite_population_correction:
        return sqrt(b)
    if b == n:
        raise ValueError(
            "Finite population correction requires a subsample smaller than "
            "the sample. Reduce subsample_size or subsample_rate."
        )
    return sqrt(b * n / (n - b))


def subsampling_info(method, correct, policy, nsamples):
    """Describe the assumptions and active settings independently of verbosity."""
    return {
        "method": method,
        "default_method": True,
        "finite_population_correction": bool(correct),
        "failure_policy": policy,
        "draws": nsamples,
        "assumptions": [
            "Rows within each sample are independent and identically distributed.",
            "Subsample fluctuations must approximate the sampling distribution "
            "of the root-n scaled endpoint errors.",
        ],
        "uniform_coverage_guaranteed": False,
        "coverage_note": "Uniform coverage is not guaranteed. Sparse cells and "
                         "near-binding feasibility restrictions can distort coverage.",
        "alternatives": [
            {"name": "Clopper–Pearson", "ci_method": "projection", "projection_method": "cp"},
            {"name": "Multinomial KL", "ci_method": "projection", "projection_method": "kl"},
        ],
        "documentation": "docs/projection.md",
    }


def print_subsampling_info(info):
    correction = "enabled" if info["finite_population_correction"] else "disabled"
    policy = {
        "iis": "Infeasible draws may trigger IIS-based assumption relaxation.",
        "conservative": "Failed draws count against both tails without relaxing assumptions.",
        "discard": "Failed draws are discarded.",
    }[info["failure_policy"]]
    print(f"Recentered subsampling (default method) with {info['draws']:,} draws")
    print(f"Finite-population correction is {correction}. {policy}")
    print("Assumptions")
    for assumption in info["assumptions"]:
        print(f"  - {assumption}")
    print(info["coverage_note"])
    if info.get("adjustment") == "gcomp":
        print("See docs/gcomp.md for regression assumptions.")
    elif "covariate_target" in info:
        print("See docs/discrete-adjustment.md for stratified Clopper–Pearson projection.")
    else:
        print("See docs/projection.md for Clopper–Pearson and asymptotic multinomial KL projection.")

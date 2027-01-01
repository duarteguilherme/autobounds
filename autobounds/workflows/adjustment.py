"""Select a conditional probability estimator once, before resampling."""

from math import prod
import warnings

import pandas as pd


def select_adjustment(context, raw, data):
    """Use covariate support and model dimensions, never an estimated effect."""
    requested = data["adjustment"]
    columns = data["covariates"]
    if not columns or requested != "auto":
        return ("empirical" if requested == "auto" else requested), None
    if (context.continuous_outcome or not data["categorical"] or data["inference"]
            or data["model"] is not None or data["do"] or data["cond"]
            or not isinstance(columns, (list, tuple))):
        return "empirical", "The data configuration requires the existing stratified workflow."
    x = raw[list(columns)]
    groups = len(x.drop_duplicates())
    base = context._default_bounder
    cells = prod(base.number_values[c] for c in base.dag.V)
    detail = f"{groups} covariate combinations in {len(raw)} rows."
    # A screening rule for compression, not a test of model validity or overlap.
    if groups < 10 or len(raw) >= groups * 2 * cells:
        return "empirical", detail + " Using observed frequencies."
    reason = None
    if (raw.isna().any().any() or set(raw) - set(columns) != base.dag.V
            or not raw.columns.is_unique or len(set(columns)) != len(columns)):
        reason = "Regression requires a complete observational table."
    else:
        # Match dummy coding, including unused levels of categorical columns.
        levels = x.nunique()
        parameters = 1 + sum(1 if pd.api.types.is_numeric_dtype(x[c])
                             else int(levels[c]) - 1 for c in columns)
        unused = any(isinstance(x[c].dtype, pd.CategoricalDtype)
                     and len(x[c].cat.categories) > levels[c] for c in columns)
        if (unused or (levels <= 1).any() or parameters >= groups
                or parameters * (cells - 1) >= len(raw)):
            reason = "The regression design has constant columns, is saturated or is too large."
        elif len(raw[list(base.dag.V)].drop_duplicates()) != cells:
            reason = "The joint logit requires all response classes."
    if reason:
        warnings.warn(f"Sparse covariate groups. {detail} {reason} Keeping observed "
                      "frequencies. Consider projection for discrete groups.", UserWarning,
                      stacklevel=3)
        return "empirical", detail + " " + reason
    reason = detail + " Fewer than two rows per joint cell on average."
    warnings.warn(f"Auto selected regression adjustment. {reason} The joint multinomial "
                  "logit assumes a correctly specified additive model with adequate overlap. "
                  "Use adjustment='empirical' to keep observed frequencies.", UserWarning,
                  stacklevel=3)
    return "gcomp", reason

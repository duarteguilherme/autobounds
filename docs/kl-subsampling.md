# Minimum-KL repair for subsampling

Use this option when sampling noise can make empirical proportions incompatible
with the assumptions. It follows the minimum-KL procedure in Sections 2 and 4.4
of the Hasse simulation guide. Install `autobounds[inference]` and run
`python -m examples.kl_subsampling` for the Appendix A example.

```python
result = problem.solve(ci=True, ci_method="kl_subsampling", nsamples=1000, seed=42)
print(result["status"], result["full_sample"], result["outer"])
if result["draws"]:
    print(result["repaired_draws"], result["unresolved_draws"])
```

Supply one raw i.i.d. discrete sample or a single fixed experimental arm.
Declare the target and assumptions as usual. Multiple arms, multiple data
sources, covariate regression, summary tables and continuous outcomes are
outside this method. Use the [projection workflow](projection.md) for
inference combining several independent tables.

## Estimation and screening

1. Compile the causal restrictions once. Compute the sharp endpoints at the
   observed frequencies if compatible. For rectangular reports a positive
   path fixes each block mass by multiplying its conditional splits. Zero
   paths impose no extra restrictions on the remaining responses.
2. If an empirical fit fails, minimize the negative multinomial log likelihood
   over the causal model. Check the fitted log loss against the solver's
   lower bound. The default absolute gap threshold is `repair_tolerance=1e-5`
   in total log likelihood units. Compute both endpoints over the latent
   distributions generating the selected fitted law. An optimizer can select
   one among multiple compatible best fits when the minimum is nonunique.
3. Screen only the full sample. The discrepancy is the minimized
   `n KL(empirical || fitted)`. The cutoff minimizes
   `(log G(t) - log alpha) / t` over `0 < t <= 1`, using the polynomial in
   [Guo and Richardson, Theorem 1](https://arxiv.org/pdf/2003.08614).
   All possible categories enter the cutoff. A positive observation in a
   provably impossible cell has infinite discrepancy. A failed screen returns
   `rejected`. Insufficient numerical accuracy returns `unresolved`. Both stop
   before sampling and return `outer=None`.

The fitted joint probabilities in `full_sample["law"]` follow lexicographic
order over the levels of `columns`, with the last column varying fastest.
The field `loss` gives the discrepancy and `gap` the absolute optimization
gap when available. The screen controls rejection under the multinomial
model. It gives no finite-sample or conditional coverage guarantee for the
subsequent subsampling interval.

## Joint calibration

Draw 1,000 subsets independently without replacement within each subset.
The default size is the integer part of n raised to the power 2/3. Override
it with `subsample_size`. Count sampling from a multivariate hypergeometric
distribution preserves the row sampling law. Supply either one `seed` or
a list of `rep_seeds`, one per draw.

Use the same estimator on every draw. For full endpoints L, U and subsample
endpoints l, u, record the larger of l − L and U − u. An unresolved draw
contributes positive infinity. Take the order statistic at rank
`ceil((1-alpha)*nsamples)`, bounded below by zero. Multiply by
`sqrt(m/(n-m))` and expand both ends equally. Clip the result to the
declared target limits. For `set_ate` the natural range is [−1, 1].

At 95% with 1,000 draws, 51 unresolved draws force an infinite cutoff.
This gives `status="full_range"` and the entire known target range. For a
custom estimand without two finite limits the result is `unresolved` with
no interval. The JSON value of an infinite `joint_cutoff` is null.
A finite cutoff gives `converged`. Always check the repair and unresolved
counts when interpreting precision.

Automatic selection uses Clarabel for affine response models with factored
log likelihoods and SCIP for nonlinear models or inconclusive conic repairs.
Force either backend with `solver="clarabel"` or `solver="scip"`.
Draws run serially. The optional `maxtime` in seconds applies to individual
solver calls. A difficult nonlinear repair can therefore be expensive when
repeated many times.

# Does separating covariate shares improve subsampling?

This is a research calculation. It changes no solver defaults. Run
`python -m examples.strata_weight_audit` from the repository root to
recreate the [coverage and width table](../reports/strata-weight-audit.csv).
There are no random draws.

## Result

Separating group shares from conditional estimates helped most when a
rare group accounted for all successes. It did not reliably recover
nominal coverage. In particular, retaining all observed groups cannot
create information about an unobserved group or within a singleton.

| Population target | n | b | Whole rows | Hybrid, local scaling |
|---|---:|---:|---:|---:|
| Binary mean, balanced groups | 24 | 9 | 93.61% | 93.57% |
| Binary mean, 5% group | 24 | 9 | 82.49% | 84.37% |
| Group share, 25% | 24 | 9 | 86.36% | 95.30% |
| Fréchet bounds, exact ties | 24 | 9 | 91.92% | 91.84% |
| Fréchet bounds, near ties | 24 | 9 | 91.97% | 92.48% |
| Group share, 1% | 1,000 | 125 | 77.60% | 93.06% |
| Binary mean, 1% group with risk 1/2 | 1,000 | 125 | 73.37% | 87.08% |

Entries measure the probability that the ideal 95% interval contains both
population endpoints. This uses the exact resampling distribution with
inverse-CDF quantiles. Finite draws and empirical quantile interpolation
in a particular package run can change the numbers. The CSV includes
fixed-share calculations as a diagnostic only. Their intended target
conditions on the observed proportions, so these population comparisons
are not a coverage test for that intended target.

### A reason for undercoverage

Take Y=X with X binary, P(X=1)=0.01. If only k successes are observed,
every subsample mean is nonnegative. The upper endpoint of the current
recentered interval is at most
`(k/n) * (1 + sqrt(b/(n-b)))`. For n=1,000 and b=125 this is below 0.01
whenever k is at most 7. That event alone has probability 21.89%. Hence
coverage cannot exceed 78.11% for this procedure, even with infinitely
many draws. This is a consequence of the recentering and scaling near
zero. The disappearance of groups is only part of the problem.

## Candidate calculation

For one endpoint T, let p be group probabilities and t the conditional
endpoints. The decomposition is exact when all terms are defined.

$$
\hat T-T = \sum_x p_x(\hat t_x-t_x)
 +\sum_x(\hat p_x-p_x)t_x
 +\sum_x(\hat p_x-p_x)(\hat t_x-t_x).
$$

For fixed finite support with positive group probabilities, i.i.d. rows,
and root-n consistent conditional endpoints, the last term is of order
$O_p(n^{-1})$. The multinomial share errors and the within-group empirical
probability errors have zero first-order cross covariance. Indeed the
within-group influence terms are proportional to
$1\{X=x\}(1\{Y=y\}-P(Y=y\mid X=x))$, whose conditional expectation
given X is zero. The joint Gaussian limit of those empirical errors
therefore separates. Continuous directional derivatives of the conditional
endpoint maps preserve independence from the share component, including
at a fixed tie. This does not imply a uniform result over local alternatives.
See [Fang and Santos](https://arxiv.org/abs/1404.3763).

For each replicate draw b_x rows without replacement within each group of
size n_x. Independently draw M from Multinomial(n, estimated shares).
The proposed perturbation on the original endpoint scale is

$$
\sum_x \hat p_x\sqrt{b_x/(n_x-b_x)}(\hat t_{x,b_x}-\hat t_x)
+\sum_x (M_x/n-\hat p_x)\hat t_x .
$$

Use the same M and within-group rows for both endpoints. Compute quantiles
after summing these terms. The second term is already on the full-sample
scale. Applying the subsampling multiplier to it again shrinks it incorrectly.
The local multiplier is exact for matching the estimated variance of a
sample mean because the conditional variance of a subsample mean is
$(1-b_x/n_x)s_x^2/b_x$. For nonlinear endpoints it is an approximation.
The CSV also reports a common multiplier, which performed similarly in
these examples but ignores differences in sampling fractions.

A pointwise asymptotic justification also needs each b_x to grow,
b_x/n_x to vanish, valid conditional subsampling limits and well-behaved
quantiles. See [Romano and Wolf on subsampling](https://www.econ.uzh.ch/dam/jcr%3Affffffff-935a-b0d6-ffff-ffffa6145f2d/metrika.pdf).
No claim here covers a growing number of sparse groups, empirical
infeasibility, IIS repair, or a data-dependent change of model.

## Enumeration details

For n=24 enumerate all group counts, successes in each group, and first
group in row order. Use the package allocation for fixed draws. Within each
group the draw count of successes is hypergeometric. Whole-row draws also
have hypergeometric group counts. Hybrid calculations convolve independent
conditional and share perturbations. A fully sampled group contributes zero
within-group variation, an optimistic limitation in the singleton case.
The 24-row scenarios use (rare share, common risk, rare risk) equal to
(.50,.20,.80), (.05,.20,.80), (.25,0,1), (.50,.50,.50) and (.25,.45,.55).
The last two use the conditional bounds [max(0,2q−1), q] for the intersection
of two events with common marginal q. All other targets are binary means.

For n=1,000 the common group has zero risk. Enumerate the rare-group count
and its successes, omitting a binomial tail of probability below 1e-12.
The share-only example also permits a direct check. Given k, the whole-row
success count follows Hypergeometric(n,k,b), and the hybrid share count
follows Binomial(n,k/n). Average interval inclusion over Binomial(n,0.01).

For an observed group of size 10 the probability of losing it in a
125-row draw is C(990,125)/C(1000,125), or 26.14%. Separate weighting
avoids deleting the group's conditional sample, but the package allocation
gives it only one observation here. Retaining a group and estimating its
conditional endpoints precisely are different requirements.

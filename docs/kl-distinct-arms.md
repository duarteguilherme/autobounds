# Pooling repeated experiments and fusing distinct factorial arms

[Reproduction script](../examples/kl_distinct_arms.py) · [Pooled risk](../reports/kl-pooled-rerun.csv) · [Wilks KL](../reports/kl-distinct-arms.csv) · [Clopper–Pearson](../reports/cp-distinct-arms.csv)

## Common interventional risk

When the common success probability p is specified by the design, pool
independent counts before constructing the likelihood ratio. With m studies
of size 100, use the binomial distribution with 100m trials and a one-degree
of freedom Wilks cutoff. At p=0.013, coverage computed by summing the
binomial probabilities over the acceptance set is as follows.

| Studies | Pooled n | Pooled KL | Pooled CP |
|---:|---:|---:|---:|
| 4 | 400 | 94.96% | 97.77% |
| 16 | 1,600 | 95.29% | 96.53% |
| 64 | 6,400 | 94.62% | 95.33% |
| 256 | 25,600 | 94.99% | 95.30% |
| 1,024 | 102,400 | 94.99% | 95.14% |

The fresh 50,000-draw simulation at m=64 gave 94.64%. The previous 81.15%
came from constructing a confidence region for separate study probabilities
and intersecting it with the common-risk restriction. That construction tests
between-study discrepancies as well. The pooled analysis assumes homogeneity
in advance and does not test for it.

## Distinct factorial risks

Let J be the number of randomized assignments for binary factors (A,B), with
B collecting all factors except A. There are 100 independent observations per
experimental arm and 100J independent observational records. The observational
distribution over assignments is uniform in the population. Its frequencies
are estimated freely. Outcomes are binary. Each assignment has its own
potential outcome. All intervention risks differ, so none are pooled.

For each design the following sampling probabilities are equally spaced in
assignment order. They specify the data generator only. Neither fitting
method assumes smooth trends or a known assignment distribution.

* Regular risks range from 0.10 to 0.85 in both sources.
* Rare risks range from 0.006 to 0.020 in both sources.
* Binding designs have natural conditional risks from 0.2 to 0.8. Experimental
  risk is the corresponding natural risk divided by J. Success under each
  assignment occurs only among its natural takers, making the population
  interval collapse to one point.
* The additional sparse design at J=256 has natural risks from 0.2 to 0.8
  and experimental risks from 0.006 to 0.020. The structural compatibility
  inequalities hold in all designs.

### What the columns measure

Both procedures see identical data in 1,000 replications per design.
For KL, arm_region checks the joint vector of experimental risks against
the chi-square cutoff for J degrees of freedom using experimental data alone.
joint_region checks the full vector of observational and experimental
probabilities under one shared cutoff for 3J−1 degrees of freedom. The CP
counterparts use the same numbers of Bonferroni-adjusted conditional splits.

The causal column checks coverage of the entire sharp population interval
for P(Y(1,B)=1), with B at its natural value. For natural masses o(a,b,y),
interventional risks h(a,b) and natural B masses p(b), the population
endpoints are

    sum_b max(o(1,b,1), h(1,b)+p(b)−1)
    sum_b min(p(b)−o(1,b,0), h(1,b)).

The sample projections solve the [reduced factorial program](kl-stress.md#factorial-fusion)
in Clarabel, with no assumed independence of treatment and potential outcomes.
Both endpoints must be covered to within 0.000001 using the solver dual bounds.
The witness column repeats the check with the primal solutions. Empty and
unresolved results count as misses. Monte Carlo standard errors are at most
1.58 percentage points per design and around 0.69 points near 95%.

### Results

Each cell below gives the percentage of joint regions containing the entire
population table vector. Each method used the same 13,000 datasets.

| Arms | Regular KL / CP | Rare KL / CP | Binding KL / CP |
|---:|---:|---:|---:|
| 4 | 94.5 / 96.7 | 93.9 / 98.2 | 94.6 / 97.0 |
| 16 | 95.5 / 97.6 | 92.5 / 98.5 | 92.5 / 96.1 |
| 64 | 94.6 / 95.8 | 80.4 / 98.4 | 93.2 / 97.0 |
| 256 | 93.3 / 97.7 | 45.6 / 97.2 | 100 / 97.5 |

The additional sparse design gave 78.1% versus 97.9%. In the 256-arm rare
design, the population interval was [0.00826, 0.50826]. Mean widths among
completed first passes were 0.596 for KL and 0.582 for CP. With regular
risks at 256 arms, the corresponding widths were 0.640 and 0.706.
Projection checks whether compatible tables inside the region can attain
the population endpoints. Those tables can differ from the true tables and
from one another.

There were no empty regions. CP covered all population causal intervals.
KL had 39 [first-pass numerical failures](../reports/kl-distinct-misses.csv)
in rare designs (3, 11 and 25 for 16, 64 and 256 arms). Counting those as
misses gave 99.7%, 98.9% and 97.5% respectively. Every other first-pass
projection covered. The summary CSVs retain those original counts.

For all 39 samples, [retries](../reports/kl-distinct-retry.csv) rescaled the
objective by a positive constant and returned solved status on both sides.
For each side we normalized the observational probabilities, clipped arm
risks to their compatibility intervals, then moved 0.01% toward compatible
empirical margins. We recomputed KL and attainable bounds from those tables.
Every witness was at least 0.003 below the KL threshold and extended the
required endpoint by at least 0.006. Thus both procedures covered in all
13,000 paired samples after verification. This is evidence for this scalar
target in these designs, not a general coverage guarantee. The same conclusion
does not extend to simultaneous inference for all assignment risks.

### Reproduction

Run with SciPy and Clarabel installed. Jobs use ten processes. Median times
in the CSVs include concurrent activity and serve as diagnostic information.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m examples.kl_distinct_arms
python -m pytest tests/test_kl_distinct_arms.py tests/test_kl_stress.py
```

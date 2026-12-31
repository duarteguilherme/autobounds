# Four calibrations for projection

[Code](../examples/kl_calibration.py) · [Causal coverage, width and time](../reports/kl-calibration.csv) · [Observable coverage](../reports/kl-observable.csv) · [Exact boundary calculation](../reports/kl-boundary.csv)

We reused the seven [affine designs and solver settings](kl-projection.md),
including the same seeds, 1,000 samples per design and 95% nominal coverage.
CP uses Bonferroni-adjusted conditional Clopper–Pearson splits. The other
three methods constrain S, the sum of sample sizes times empirical-to-model
KL divergences over independent tables. The first uses the
[Agrawal bound](https://arxiv.org/pdf/1904.02291), the second uses the
asymptotic chi-square quantile divided by two (Wilks), and the third uses
a finite-sample bound on E exp(S/2) derived below. The third method is
conservative. Exact enumeration is used for validation only.

| Mean projected width | CP | Agrawal | Wilks | Half-moment |
|---|---:|---:|---:|---:|
| Trial | 0.186 | 0.225 | 0.141 | 0.223 |
| Rare event | 0.021 | 0.035 | 0.015 | 0.035 |
| Strong IV | 0.474 | 0.499 | 0.401 | 0.465 |
| Binding IV inequality | 0.932 | 0.959 | 0.827 | 0.918 |
| Observational | 0.579 | 0.598 | 0.567 | 0.586 |
| Factorial | 0.685 | 0.712 | 0.672 | 0.702 |
| Fused | 0.300 | 0.383 | 0.304 | 0.344 |

In fusion, the KL cutoffs were 21.227 (Agrawal), 9.838 (Wilks) and
15.093 (half-moment). Median times per interval including both endpoints
were 1.47 ms for CP, 1.86 ms for Agrawal, 1.98 ms for Wilks and 1.90 ms
for the half-moment calibration. Computing all moment certificates once took
1.24 seconds, excluded from timings. They depend only on sample sizes.

Distinguish containment of the true observable tables from containment of
the entire causal identified interval. The former suffices for the latter.
In fusion, CP contained the true tables 96.4% of the time, versus 95.0% for
Wilks, 99.9% for half-moment and 100% for Agrawal. All four covered the
causal interval in every fusion sample. Different tables can support the
same causal endpoints. Small empirical differences should be interpreted
with sampling error in mind (about 0.7 percentage points at 95%).

## A boundary counterexample for Wilks

Take two independent binomial arms of size 500, control risk zero and
treated risk p = 0.006. To test whether the projected interval includes
the true risk difference p, minimize S over candidate risks (x−p,x).
With k observed treated successes, the log likelihood up to a constant is

    n log(1+p−x) + k log(x) + (n−k) log(1−x).

It is concave on [p,1]. The maximizing x is the smaller root of
2n x² − [n(2+p)+k] x + k(1+p) = 0 clipped to that segment, including
the limiting endpoint cases. Enumerating all 501 outcomes, Wilks includes
the target just for 1 ≤ k ≤ 8. The exact coverage probability is
0.94697851. CP covers 0 through 14 and the other two methods cover 0
through 15. This is a counterexample to uniform 95% coverage for Wilks.

## Derivation of the half-moment bound

For a binomial observation K with size n and success probability p, let
D be n times binary KL from K/n to p. Put m=floor(n/2), l=n−m.
Define v_j(p) to be the vector of square roots of Binomial(j,p) masses.
Its Euclidean norm is one. For k from 0 to n, set i=floor(k/2), h=k−i,
and define

    c_k = choose(n,k) sqrt((k/n)^k (1−k/n)^(n−k)
                           / (choose(m,i) choose(l,h))).

Use 0^0=1. Direct expansion gives E exp(D/2) = v_m' B v_l,
where B[i,h] receives c_k and all other entries are zero. For even n
symmetrize B by averaging with its transpose, which preserves the form
since m=l. For odd n it is rectangular. The formula extends to p=0,1
by summing only over the support or by continuity.

The spectral norm of B bounds the expression for every p. For even n,
B is symmetric and nonnegative, so Bx ≤ Lx for any strictly positive
witness x implies norm ≤ L by the maximum row sum after diagonal scaling.
For odd n apply the same argument to B B' with L². Entrywise majorants
preserve these inequalities. The code verifies L=1.54 for every integer
n between 1 and 2,000, with L=1.48 at 500, 600, 700, 800 and 2,000.
Use L=1 for an empty split. No extrapolation to larger sizes is assumed.

### Numerical verification of the matrix bounds

The implementation rounds c_k up on a 1/10000 grid, comparing twice
its log with lower bounds for twice the grid logs. Decimal logarithms
use 40 significant digits. Truncating scaled logs (scale 10^13) costs
less than two integer units per log including rounding. In twice log c_k
the absolute coefficients on log factorial summands total at most 6n,
and the two empirical entropy terms cost at most another 2n in absolute
coefficients. Adding 32n integer units is conservative. Subtracting two
units from the scaled double log grid covers truncation and rounding.
All arguments to the logarithm are positive, with the 0 log 0 terms
defined separately. Fixed-point sums fit signed 64-bit integers.

Power iteration only proposes witnesses. After scaling and rounding the
positive vector to integers no larger than 10^6, the code checks the
inequalities with integers. Matrix entries in grid units are at most
20,000 and a bidiagonal product has at most four summands per row,
so intermediates are at most 1.6 × 10^15. The checks fail closed.

### From binomials to independent tables

The chain rule factors each multinomial likelihood ratio into binary
splits, with zero contribution for an empty parent. Reveal the splits
in parent-before-child order. Conditional on previously revealed counts,
the next count is binomial with its known parent size. Use the fixed-size
bound for the root and the maximum over all possible sizes up to n for
every later split. Iterated conditioning bounds the moment by the product
of these constants. Multiply across independent tables. If that product
is H, Markov's inequality gives the cutoff 2 log(H/alpha). This is uniform
in the underlying cell probabilities under the specified sampling model.
Floating-point optimization still has ordinary solver tolerances.

## Reproduction

Use SciPy and Clarabel as in the [original benchmark](kl-projection.md).

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m examples.kl_calibration
python -m pytest tests/test_kl_calibration.py tests/test_kl_projection_comparison.py
```

Tests also enumerate small binomial moments and the complete trinomial
count space for 16 observations at 66 parameter points. These numerical
checks supplement the uniform bound.

# Reducing nonlinear projections

This [research prototype](../examples/projection_reductions.py) leaves the public
API unchanged. It asks two separate questions. Can we get closer to the extrema
of the existing confidence region within a short time budget? Can we also
improve the region itself under the graph assumptions?

## Results with the existing confidence region

The [paired benchmark](../reports/projection-paired.csv) used the same ten
samples per graph, n=1,000, nominal simultaneous coverage 95%, alternating
method order, with in-process sequential SCIP solves capped at 250 ms per
endpoint. Times include construction from cell counts. All SCIP projections hit
the time limit on at least one side. These comparisons measure time to the
reported interval, with different optimization gaps.

| Target | Median SCIP time | Median reduced time | Median SCIP width | Median reduced width |
|---|---:|---:|---:|---:|
| Front-door ATE | 521 ms | 23 ms | 0.290 | 0.289 |
| Parallel mediators, probability of benefit | 290 ms | 62 ms | 0.521 | 0.410 |
| Napkin ATE, outer calculation only | 579 ms | 0.29 ms | 1.007 | 0.555 |

The separate [napkin feasibility experiment](../reports/napkin-feasibility.csv)
combined the outer calculation with a single constant-objective SCIP solve
retaining all original equations. Median total time over 100 samples was 85 ms.
All 100 supplied a feasible witness. A witness establishes nonemptiness only.
A timeout without a witness must remain unresolved, and a proven infeasible
model must override any numerical outer interval.

The [100-sample comparison](../reports/projection-reductions.csv) reuses the
[previous stress runs](../reports/nonlinear-stress.csv). Mean widths changed
from 0.299 to 0.297, 0.524 to 0.408 and 0.934 to 0.543 respectively. All reduced
intervals contained the population identified interval in those samples. No
SCIP feasible endpoint exceeded the reduced interval by more than 0.000001.
The 100 runs per design provide limited coverage evidence. They say little
about rare failures. Front-door results also matched the analytic formula on
all 100 samples.

## Separately affine objectives

After linearization, isolate the equation defining the unconstrained objective.
Connect variables occurring together in any remaining affine row. Components
give a Cartesian product of bounded polytopes. Check feasibility even for
components absent from the objective. Reject nonlinear feasibility constraints
and products containing two factors from the same component, including squares.

For any global optimizer, fix all components but one. The objective is affine
in the free component, so an optimal vertex exists. Replacing one component
at a time gives an optimum at a tuple of vertices. Enumerate vertices of the
small components, leave the largest component as an LP, and batch the LPs in
a block diagonal system for each direction. Each copy has separate variables,
so optimizing the sum optimizes every copy. Take the smallest or largest
individual objective including its constant term.

This argument is exact in real arithmetic. The prototype enumerates active
bases numerically and uses floating-point LP solutions. Rank tolerances,
duplicate vertices and ill-conditioned bases require further work before
using this as a certified production solver. It rejects large enumeration
jobs. A production implementation should use exact vertex checks or certified
outer relaxations and fall back to the original program when necessary.

## Napkin with two independent latent roots

Write w for P(W=1). For each z and x let a_j be P(X=x|W=j,Z=z) and
b_j be P(Y=1|W=j,Z=z,X=x). Intervening on Z gives the mixture with
weights (1−w) and w. In this graph X(z) and Y(x) are independent. Consequently
the same risk r_x satisfies, for each z,

    [(1−w)a_0 + w a_1] r_x = (1−w)a_0 b_0 + w a_1 b_1.

The equation remains true at zero mass. If zero mass is possible use [0,1]
for that risk from that z. Otherwise the normalized weight of b_1 increases
in w and a_1 and decreases in a_0. Evaluate the extreme weights and the
endpoints of both b intervals. Split the confidence interval of w into 32
subintervals. In each, intersect risk bounds over z, bound r_1−r_0 using
both risks in that same subinterval, then take the hull across subintervals.
This covers the continuum without requiring denominators to be bounded
away from zero. Only necessary restrictions have been used. In the 100
samples, the reduced width exceeded the width between SCIP feasible
witnesses by 0.00096 on average and at most 0.0088. Sharpness remains open.

## Changing the confidence region

For the parallel mediator graph with independent errors, M and N are
independent given X and Y is independent of X given M,N. Pool counts for
M|X, N|X and Y|M,N. The eight corresponding binomial intervals get equal
Bonferroni budgets. Assignment prevalence drops out of this intervention
contrast and is unrestricted. Each conditional count is binomial given its
parent count under i.i.d. sampling. Dependence between counts does not
invalidate the union bound. These restrictions must be known in advance.

The [pooling experiment](../reports/projection-pooling.csv) reduced mean width
from 0.4080 to 0.3888 (4.7%) and improved 98 of 100 samples. Both regions
covered all 100. The regions need not be nested. Pooling can mask discrepancies
between strata that the original confidence region would detect. It should
be evaluated separately for sensitivity to model violations.

## Reproduction

Run from the repository root with SciPy and SCIP installed. The checked-in
stress CSV supplies the prior SCIP comparison. Use the same topological order
X,M,N,Y for the parallel design because conditional regions depend on order.
The paired runs explicitly fix that order.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m examples.projection_reductions
python -m pytest tests/test_projection_reductions.py
```

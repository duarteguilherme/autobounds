# Projection and recentered subsampling

Use projection when the goal is simultaneous coverage of the whole identified
interval and the sampling assumptions below hold. Leave room for wider intervals,
especially with many rare categories. Automatic inference attempts
[directional inference](directional.md) first and falls back to corrected
subsampling.

```python
# After problem.read_data(raw=df) and problem.set_ate("X", "Y")
result = problem.solve(ci=True, ci_method="projection", alpha=0.05)
print(result["status"], result["outer"])
```

## Automatic solver selection

Install `autobounds[inference]` for SciPy and Clarabel. The default
`solver="auto"` checks the compiled objective and **every** constraint after
response reduction and zero elimination. Affine programs can use Clarabel.
If Clarabel is unavailable, the model remains nonlinear, or a numerical exit
is inconclusive, AutoBounds uses SCIP with the same projection method.
This includes a SCIP cross-check on apparent conic infeasibility. A positive
count on a cell proven impossible by zero elimination gives
`solver="presolve"` and `status="infeasible"` immediately. You can force
`solver="scip"` or require a successful conic solve with `solver="clarabel"`.
The latter raises an error when the conic path cannot deliver both endpoints.
Solver choice here applies only to projections. Check `status` before using
`outer`, especially on time-limited nonlinear solves.

## Joint likelihood projection

```python
result = problem.solve(ci=True, ci_method="projection", projection_method="kl")
print(result["solver"], result["status"], result["outer"])
```

The default `projection_method="cp"` uses the simultaneous binomial intervals
described below. The opt-in `"kl"` method requires independent multinomial
samples conditional on arm sizes. It sums twice the log likelihood ratio
over all samples, with a single asymptotic chi-square cutoff. Degrees of
freedom equal the sum of the table sizes minus one per table, counting
unobserved categories. Zero counts contribute no log term. Positive counts
require positive fitted mass. The asymptotic cutoff can under-cover in sparse
tables and has no uniform finite-sample guarantee. See the
[stress tests](kl-stress.md). For repeated independent samples of a common
distribution, concatenate the raw rows in one call when pooling is justified.
Separate calls retain separate empirical tables and degrees of freedom.

For a Cartesian cell, the log of its probability is the sum of logs of
nonnegative affine block masses. AutoBounds checks the full support before
splitting the log. A cell that fails the check keeps its polynomial equality.
Clarabel uses exponential cones for log terms. The objective and all
non-log constraints must still be affine, including any user assumptions.
This test is sufficient and can miss other convex formulations.

## Fusing observational and experimental samples

Use one causal problem for all sources. Each call records one raw discrete
sample. For a binary factorial experiment and an observational table, the
target below intervenes on A while leaving B at its natural value.

```python
from autobounds import DAG, causalProblem

graph = DAG("A -> Y, B -> Y, U -> A, U -> B, U -> Y", unob="U")
problem = causalProblem(graph)
problem.read_data(raw=observational)  # A, B, Y
for (a, b), frame in arms.items():  # each frame contains Y
    problem.read_data(raw=frame, do=f"A={a},B={b}")
problem.set_estimand(problem.p("Y(A=1)=1"))
result = problem.solve(ci=True, ci_method="projection", alpha=.05)
print(result["status"], result["outer"], result["sources"])
```

For one combined experimental table, replace the loop with
`problem.read_data(raw=experiment, do=["A", "B"])`. Each distinct assignment
defines a separate arm. Columns A and B specify the randomized intervention
and never constrain natural treatment frequencies. An absent arm adds no
information. A fixed assignment may also appear in the frame if every row
agrees. Both formats work with `load_data(raw=..., do=...)` too. Use
`read_data` to defer constructing the data constraints until solve time.

The [runnable example](../examples/factorial_projection.py) compares each
source alone with the fused problem. Run `python -m examples.factorial_projection`.
Under CP the binary observational sample uses seven splits and each of four arms uses
one. All 11 share the global error budget, so each split receives alpha/11.
`sources` gives the 1-based source index, intervention, row count, split count
and total error allocation per arm. `sample size n` sums the rows supplied
across sources. Repeated calls remain separate even for identical designs.

## What Clopper–Pearson projection covers

Specify the graph, categories, reported variables, assumptions, sources and
estimand before sampling. All sources must share the relevant causal law.
Within each sample or arm assume i.i.d. observations from the corresponding
observational or intervention distribution. With random arm sizes these
assumptions must hold conditional on the assignment design and arm sizes.
No independence between sources is needed for the union bound when the
component guarantees hold under that conditioning. This construction does
not handle arbitrary finite-population randomization, selection across
populations, adaptive arm selection or clustered observations.

Include adjustment variables as graph nodes. Separate covariate workflows,
conditional tables, summary probabilities and continuous outcomes are
outside this implementation. Install the inference extra for SciPy.

In graph order, split each prefix into its possible next categories. For a node
with d categories, use the first d−1 children and let normalization determine the
last. Sum the product of non-intervened cardinalities minus one per tree
over all samples and arms to obtain K. For each child, conditional on the
prefix count, its count is binomial.
Use a two-sided [Clopper–Pearson interval](https://stat.ethz.ch/R-manual/R-patched/library/stats/html/binom.test.html)
with tail probability alpha/(2K). An empty prefix contributes [0,1] and still
counts toward K. A zero child in a positive prefix retains a positive upper limit.

For nonrectangular reports, use joint prefix probabilities in the
corresponding intervention world. This can introduce nonlinear constraints.
For rectangular reports the earlier history in other independent response blocks
cancels on positive paths. Given the observed inputs, write B for the probability
of the history in the current block and C for the corresponding child probability.
Impose L B ≤ C ≤ U B. At B=0 the child already has mass zero. No positivity
assumption or empirical root substitution is needed. The region depends on the
fixed variable and category order.

By the union bound, all positive-probability conditionals satisfy their
intervals simultaneously with probability at least 1−alpha. True zero-probability
prefixes have zero observations almost surely. On this event every structural
law consistent with the population report remains feasible, so minimizing and
maximizing the estimand gives simultaneous finite-sample coverage under the
model. This argument assumes valid optimization bounds. Check status and
endpoint gaps. The outer interval uses dual bounds and can be absent. An empty
projection means no compatible law in the region. An incompatible empirical
table alone does not imply an empty projection.

## Simulation

Each of 13 designs used 2,000 paired datasets at each n, with 499 draws without
replacement of size floor(n^0.7) per compatible dataset. The corrected
subsampling interval subtracts sqrt(b/(n−b)) times the 97.5th percentile of
lower endpoint changes and the 2.5th percentile of upper endpoint changes
from their respective full-sample estimates. Incompatible draws are discarded.
Unusable full samples, all-invalid draws and reversed intervals count as misses.
Widths average over usable intervals. The Monte Carlo standard error is about
0.49 percentage points at 95% coverage and at most 1.12 points per cell.

The [simulation CSV](../reports/projection-comparison.csv) includes true endpoints,
return rates, conditional coverage, mean widths, discarded draw fractions and
computation times. Coverage uses exact model-specific formulas or small LPs,
with multivariate hypergeometric draws from cell counts. This isolates statistical
performance from solver time limits. IV envelopes come from the convex hull of
16 deterministic response types. For mediation, the minimum forced overlap for
outcome y is the positive part of the largest P(M=m|X=0)+P(M=m,Y=y|X=1)−1.
This follows by matching mediator categories across arms while avoiding the
same category for outcome y. Only a single category can force overlap. Where
mediators differ, the cross-world outcome can take either value. Thus the
cross-world mean ranges from forced overlap for y=1 to one minus forced
overlap for y=0. Subtract control risk and optimize over the two tables.

The rare outcome has risks 0 and 2/n under balanced assignment. The rare arm
has prevalence 1/n. Weak overlap has opposite treatment probabilities 2/n and
1−2/n in equally frequent strata. These sequences retain sparse cells as n grows.
In the IV face design an instrumental inequality binds. The near face mixes in
1% uniform response types. Under no uptake, observed outcome rates must agree
exactly across instrument arms for empirical feasibility. Mediation uses five
uniform levels or 96% at one level, with risks 0.25 and 0.75 across arms.

### Empirical coverage at 95% nominal

P denotes projection and S denotes corrected subsampling. Widths are in outcome
probability units. Each coverage and return column is a percentage.

| Design | P 100 | S 100 | P 1000 | S 1000 | S returns 1000 | P width 1000 | S width 1000 |
|---|---:|---:|---:|---:|---:|---:|---:|
| balanced | 100.00 | 94.60 | 99.95 | 94.40 | 100.00 | 0.198 | 0.112 |
| rare outcome | 100.00 | 61.95 | 100.00 | 62.25 | 100.00 | 0.023 | 0.005 |
| rare arm | 100.00 | 48.95 | 100.00 | 46.15 | 100.00 | 1.042 | 0.443 |
| absent arm | 98.65 | 92.30 | 98.65 | 94.20 | 100.00 | 1.066 | 1.053 |
| adjusted | 100.00 | 90.70 | 100.00 | 95.65 | 100.00 | 0.314 | 0.124 |
| weak overlap | 100.00 | 59.95 | 100.00 | 51.85 | 89.75 | 1.060 | 0.471 |
| strong IV | 100.00 | 95.20 | 100.00 | 94.85 | 100.00 | 0.479 | 0.312 |
| IV ties | 100.00 | 95.35 | 100.00 | 90.65 | 100.00 | 1.152 | 1.074 |
| IV near face | 100.00 | 49.15 | 100.00 | 52.35 | 55.65 | 0.939 | 0.647 |
| IV face | 100.00 | 50.85 | 100.00 | 46.15 | 47.95 | 0.935 | 0.642 |
| no uptake | 100.00 | 0.75 | 99.45 | 0.05 | 0.05 | 1.107 | 1.043 |
| five levels | 100.00 | 91.85 | 100.00 | 94.60 | 100.00 | 1.283 | 1.076 |
| dominant mediator | 100.00 | 93.60 | 100.00 | 94.45 | 100.00 | 0.511 | 0.232 |

Projection returned an interval in every simulation. On the IV face at n=1,000,
subsampling covered 96.25% conditional on a usable interval, but only 47.95%
of samples produced one. With no uptake, just one sample out of 2,000 produced
a usable interval. The associated mean width therefore describes a single run.
For the rare outcome, a sample with no events cannot generate an event in any
subsample. The scale correction cannot restore this missing variation.

## End-to-end timing

The [timing CSV](../reports/projection-timing.csv) records seconds for one
public solve call per method and design at n=1,000. Both used theta=-1 and
a 10-second limit per optimization run. Subsampling used 49 replications
and four workers. These timings include process startup, model replay and
SCIP. Other jobs were running on the same machine. Treat these as illustrative
single runs. The coverage experiment above used 499 replications.

| Design | Projection (s) | Subsampling (s) |
|---|---:|---:|
| Balanced | 0.64 | 9.77 |
| Rare outcome | 0.64 | 11.43 |
| Adjusted | 1.10 | 140.85 |
| Strong IV | 0.69 | 15.03 |
| IV ties | 0.64 | 10.99 |
| Five levels | 1.60 | 21.99 |

All projection endpoints agreed with the independent calculations within
0.00002. The adjusted subsampling run returned [0.14352, 0.29156] versus
[0.15470, 0.28137] using the same sampled rows and exact formulas. Treat this
time-limited run as unresolved for accuracy. The other subsampling intervals
agreed within 0.00002. The simulation uses the exact adjusted formulas.

With specialized implementations the speed ranking can change. At n=1,000
the strong IV median per dataset was 5.63 ms for two projection LPs and
1.61 ms for vectorized subsampling using precomputed facets. For the balanced
trial those medians were 0.031 and 0.334 ms. These exclude one-time setup.

## Reproduce from the repository root

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m examples.projection_comparison --workers 6
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m examples.projection_timing
python -m pytest tests/test_projection.py
```

## Nonlinear follow-up

The earlier tables mostly concern problems with linear or simple endpoint
calculations. In these additional experiments the degree is measured **after**
AutoBounds linearization. Use `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m examples.nonlinear_projection`
to regenerate the three CSVs below. The experiments use n=1,000.

### Coverage with exact endpoint calculations

The binary graph X→M, X→Y, M→Y has independent response blocks. The probability
of benefit P(Y(1)=1,Y(0)=0) multiplies unknown mediator and outcome response
probabilities even at a fixed empirical table. For any mediator pair, the
Fréchet bounds on benefit can be attained for every pair simultaneously by
using a common uniform variable for the outcome thresholds and reversing one
arm for the upper bound. The costs are monotone in each arm's risks. Optimize
the mediator coupling over its two extremes, checking rectangle corners and
intersections with the two diagonal break lines. For front-door ATE, optimize
the product of the mediator risk difference and the standardized outcome
contrast at the conditional interval endpoints.

The [coverage experiment](../reports/nonlinear-coverage.csv) uses these formulas
on 2,000 samples per design, 499 subsamples of size 125 and the same 95% target.
The regular benefit truth is [0.525, 0.725]. The tied design sets all outcome
risks to 0.5. The sparse design sets mediator risks to 0.002 and 0.998.
The rare design has outcome risks zero and 0.002 across treatment arms.

| Target | Projection coverage | Subsampling coverage | Mean widths P / S |
|---|---:|---:|---:|
| Probability of benefit | 100% | 94.60% | 0.478 / 0.292 |
| Tied risks | 99.95% | 91.65% | 0.568 / 0.573 |
| Sparse mediator | 99.95% | 94.15% | 0.251 / 0.173 |
| Rare outcome | 100% | 63.70% | 0.028 / 0.005 |
| Front-door ATE | 100% | 94.75% | 0.296 / 0.100 |

### Direct nonlinear optimization

[Single-dataset timings](../reports/nonlinear-timing.csv) sum model construction,
reduction and sequential SCIP endpoints in-process. Cases ran concurrently.
Run 0 is projection with 2 seconds per endpoint. Run 1 fits the empirical
table. Runs 2–20 fit 19 subsamples with 0.5 seconds per endpoint, the same
budget as run 1. Totals exclude quantile computation and public API startup.
The 19 draws are for timing only. A star marks an unfinished projection.

| Case | Projection / empirical degree | Projection seconds | Empirical + 19 draws seconds |
|---|---:|---:|---:|
| Benefit | 2 / 2 | 0.59 | 1.77 |
| Tied | 2 / 2 | 2.52* | 2.40 |
| Sparse | 2 / 1 | 0.48 | 0.57 |
| Front-door | 2 / 1 | 4.31* | 1.35 |
| Napkin | 2 / 2 | 4.37* | All infeasible |
| Parallel mediators | 3 / 3 | 1.00 | All infeasible |

The [stress experiment](../reports/nonlinear-stress.csv) used 100 new samples
per graph and a 0.25-second SCIP limit per endpoint. The napkin graph has two
independent latent roots and ATE 0.30. The parallel graph has independent
response blocks, X→M, X→N, M→Y and N→Y. Its benefit interval is [0.021, 0.294],
obtained by enumerating the extreme couplings for M and N and solving the
remaining outcome LP at each combination. Multilinearity guarantees an
optimum at a vertex of each separate response polytope.

All 100 projections per graph covered using finite dual bounds. **No projection
finished both endpoints** within this budget. The median sum of absolute endpoint
gaps was 0.0012 for front-door, 0.391 for napkin and 0.111 for parallel mediators.
Mean outer widths were 0.299, 0.934 and 0.524 respectively. These numbers
include optimization slack. The experiment cannot establish tightness or
a general speed ranking.

For napkin and parallel mediators, every empirical fit was infeasible. Exact
empirical frequencies can violate population equality restrictions even when
the generating model is correct. Recentered subsampling then lacks the
full-sample estimate it needs. No conditional coverage can be estimated for
those cases. This finding applies to the exact empirical fit used here.

See the [algebraic reduction experiments](projection-reductions.md) for faster nonlinear projections and a separate evaluation of pooling.

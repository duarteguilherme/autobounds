# Choosing an inference default for AutoBounds

[Coverage, width, return rate and repair summary](../reports/ci-summary.csv)
 · [Public API timings](../reports/ci-api-runtime.csv)
 · [Matched verification](../reports/ci-verify.csv)
 · [Nonlinear stress tests](../reports/ci-nonlinear-paired.csv)
 · [Longer limits](../reports/ci-extended.csv)

Minimum-KL repair makes subsampling useful at IV boundaries where empirical
frequencies often contradict the model. It leaves sparse designs vulnerable
to undercoverage, and repeated nonlinear repairs can exhaust the optimization
budget. For a reliability-first default on supported discrete problems,
I would choose Clopper–Pearson (CP) projection and keep KL-repaired
subsampling available for more informative intervals. The benchmark does
not change the package defaults.

## What the paired runs measure

Each of 36 designs uses 1,000 independent datasets. All four procedures
see the same full samples. Coverage means the interval contains both true
endpoints. A missing or reversed interval counts as a miss. Mean width and
conditional coverage use returned intervals only. At 95% coverage the
Monte Carlo standard error is about 0.69 percentage points per design.
Differences of a percentage point deserve little weight.

The table shows coverage in percent and mean width in outcome units. A
dash means the timed computation did not establish the optimized width.

| Design | CP | Wilks KL | Ordinary subsampling | KL-repaired subsampling |
|---|---:|---:|---:|---:|
| Balanced trial | 100 / .198 | 99.4 / .161 | 96.3 / .113 | 96.2 / .113 |
| Randomized 2 × 2 factorial | 100 / .303 | 100 / .210 | 95.7 / .111 | 96.3 / .112 |
| Five-level mediation | 100 / 1.283 | 100 / 1.210 | 93.7 / 1.076 | 94.4 / 1.076 |
| Dominant mediator level | 100 / .510 | 100 / .439 | 93.2 / .232 | 93.2 / .232 |
| Strong IV | 100 / .480 | 100 / .413 | 96.1 / .313 | 96.0 / .314 |
| IV ties | 100 / 1.151 | 100 / 1.109 | 92.3 / 1.074 | 92.8 / 1.076 |
| Binding IV inequality | 100 / .938 | 100 / .851 | 49.4 / .648 | 96.1 / .635 |
| Near binding IV inequality | 100 / .939 | 100 / .853 | 50.0 / .651 | 95.1 / .637 |
| No treatment uptake | 98.8 / 1.107 | 99.9 / 1.114 | 0 / 1.029 | 94.4 / 1.062 |
| Synthetic EM boundary | 100 / .979 | 100 / .948 | 41.6 / .907 | 94.9 / .907 |
| Synthetic EM interior | 100 / .878 | 100 / .741 | 95.4 / .566 | 94.9 / .568 |
| Front-door | 100 / .296 | 100 / — | 94.4 / .100 | 95.8 / .102 |

At the IV boundary, ordinary subsampling returned intervals on 504 datasets
and covered on 494, or 98.0% conditional on return. Repaired subsampling
returned all 1,000 and covered on 961. It repaired 49.6% of full samples and
48.9% of draws. With no uptake the ordinary method returned just one interval
and missed. The repaired method repaired 99.7% of full samples and 98.8% of
draws. No screen rejected a full sample in the reduced study.

## How sparse is too sparse?

![Paired coverage by expected count](../reports/ci-sparsity.png)

At n = 1,000 the rare outcome has risk zero under control and 2k/n under
treatment, with equal assignment. The rare arm has prevalence k/n, and
outcome risks are .25 and .65. Weak overlap uses equal strata with treatment
probabilities 2k/n and 1−2k/n. Each minority treatment-by-stratum cell has
expected count k. Small k can leave entire arms absent. Allowing an
unidentified risk to range over [0,1] can increase coverage in this case,
so coverage does not have to rise monotonically with k.

| Expected count | Repaired, rare outcome | Repaired, rare arm | Repaired, weak overlap |
|---:|---:|---:|---:|
| 1 | 64.6% | 52.8% | 59.0% |
| 2 | 88.2% | 39.6% | 41.8% |
| 5 | 87.9% | 62.8% | 51.6% |
| 10 | 92.8% | 79.6% | 76.2% |
| 20 | 91.3% | 92.6% | 93.2% |
| 30 | 93.3% | 93.4% | 95.3% |
| 50 | 96.0% | 96.6% | 95.4% |
| 100 | 94.6% | 96.0% | 95.8% |

All empirical tables in these three families were compatible. The two
subsampling workflows differ here through subset size and joint versus
separate calibration. The gain cannot be attributed to fitting a new law.
Fifty expected observations worked well in these examples. This is no
general cutoff, and an observed count is a random quantity. The simulations
do not establish coverage after choosing a method from the observed counts.

## Computational cost

[Serial API calls](../reports/ci-api-runtime.csv) used one sample per case,
39 draws for each subsampling workflow and a five-second solver limit.
Times are seconds per call, including imports on first use and worker startup.
Some benchmark jobs overlapped. Ordinary subsampling uses the existing
SCIP workflow. Repaired subsampling reuses a compiled program. These are
implementation timings and do not isolate the cost of repair.

| Sample | CP | KL | Ordinary | Repaired |
|---|---:|---:|---:|---:|
| Five-level mediation, first calls | .055 | .415 | 41.43 | .559 |
| Balanced trial | .005 | .003 | 26.86 | .027 |
| Synthetic EM boundary | .014 | .006 | 26.51 | .081 |
| Binding IV inequality | .009 | .006 | 26.57, undefined | .093 |

Separate 1,000-draw runs of the public repaired workflow took 2.11 seconds
for the IV boundary, 2.40 for no uptake, 1.86 for the EM boundary, 0.53 for
the rare arm, 5.59 for weak overlap and 8.43 for five-level mediation.
[The six checks](../reports/ci-verify.csv) matched the reduced calculations
in repair counts and within 0.000001 in endpoints. The reduced simulation
times in the summary CSV use model-specific formulas, often vectorized, and
are unsuitable for forecasting public API latency.

### Nonlinear stress tests

Separate runs used 12 datasets per design, 39 draws and a 0.5-second limit
per optimization. The first two datasets were repeated with five seconds.
The 39-draw experiment measures numerical feasibility. It cannot estimate
nominal coverage reliably. Two unresolved draws force a full-range interval.
Projections used the public compiled constraints with sequential in-process
SCIP endpoints. Ordinary subsampling used the same empirical constraints as
the repair workflow with separate calibration and discarded failures.
An unavailable anchor can reflect incompatibility or incomplete optimization.

* With exclusion, monotonicity and homogeneity (EMH), all 24 repaired runs
  gave [−1,1]. The two populations averaged 11.6 and 11.8 unresolved draws.
  All four longer retries also returned the full range, taking 57–86 seconds
  each. CP and KL often hit their limits too. Across the four longer EMH
  runs, the largest combined primal–dual gaps were .0017 and .0097.
* In the napkin graph no ordinary run produced an anchor and none of the
  repaired fits resolved. Neither of the longer fits resolved. CP and KL
  produced finite outer intervals but hit both time limits on all 12
  samples. At five seconds per side the two CP gaps were .0014 and .0016,
  and the KL gaps were .0360 and .0354.
* Front-door subsampling completed in every stress run. In the main study
  the 1,000 KL front-door projections used .25 seconds per side. Feasible
  endpoint witnesses straddled the true effect on all 1,000, establishing
  containment even though SCIP never finished both endpoints. Mean outer
  width .429 includes optimization slack. The other three methods used
  sharp reduced formulas.

## Designs and computation

The Hasse guide provided sample sizes, effects and examples. I could not
locate the original influenza and reflux population tables. The two synthetic
models use equal instrument probabilities and never-taker, complier and
always-taker shares (.60,.15,.25) and (.20,.65,.15). Untreated risks are
(.30,.12,.55) and (.30,.20,.45). Add −.120 and .309 respectively for treated
risks. The first population has a binding inequality because the treated
complier risk is zero. Sample sizes are 2,861 and 293. The coverage study
imposes exclusion and monotonicity (EM). The stress tests add homogeneity.
These synthetic analogues match selected features of the guide’s populations.

Other samples have size 1,000. The factorial experiment randomizes four
assignments equally and uses risks (.10,.40,.55,.70). The target is the
effect of the first factor averaged equally over the second. Multiple-source
fusion is outside the repaired method. See [the previous designs](projection.md)
for IV, front-door and mediation laws.

* CP uses simultaneous split intervals. KL uses the asymptotic joint cutoff
  with one fewer degree of freedom than the number of cells. Conditional
  risk calculations profile out unrestricted assignment probabilities.
  The weak-overlap computation brackets the stratum weight with 65 points.
  The feasible and relaxed endpoints differed by at most .0011 and agreed
  on coverage for all 8,000 samples. For mediation the likelihood program
  couples the two potential mediator and outcome margins.
* Each subsampling workflow requests 1,000 draws without replacement on
  the same full dataset, with separate draw streams. Ordinary uses the
  integer part of n to the .7 power and separate endpoint quantiles.
  [Repaired](kl-subsampling.md) uses the integer part of n to the 2/3 power,
  a joint order statistic and the Guo–Richardson screen. Both use the
  finite-population correction. The original workflow discards failures
  and may stop before drawing. Conditional coverage and return rates are
  therefore reported separately.
* The IV likelihood repair pools the violated complementary shares. Under
  EM the calculation enumerates binding inequality subsets, pools the
  corresponding cells, and proportionally rescales the residual arm counts.
  It keeps the best feasible likelihood. This avoids millions of repeated
  solver calls. The remaining compatible designs use the empirical law.

## Reproduction

From the repository root with the inference and plotting dependencies installed,
run the following commands. Time-limited SCIP outcomes depend on machine load.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m examples.ci_paired
python -m examples.ci_boundary
python -m examples.ci_frontdoor
python -m examples.ci_stress_test
python -m examples.ci_extended
python -m examples.ci_api_runtime
python -m examples.ci_verify
python -m examples.ci_summary
python -m pytest tests/test_ci_paired.py -q
```

[Gradient draws](../reports/ci-gradient.csv) · [IV and mediation draws](../reports/ci-boundary.csv) · [Front-door KL draws](../reports/ci-frontdoor.csv)

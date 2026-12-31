# Joint multinomial KL versus Clopper–Pearson

[Benchmark code](../examples/kl_projection_comparison.py) · [Direct results](../reports/kl-projection.csv) · [LP cross-checks](../reports/kl-cuts.csv)

For these affine response models the main cost of a joint likelihood region
was interval width. Across seven designs, direct conic optimization took
about 1.1 to 1.24 times the median runtime of conditional Clopper–Pearson (CP).
The LP cutting-plane implementation was considerably slower.

## Statistical comparison

Each design has 1,000 paired independent simulated datasets. Coverage means
containing both sharp population endpoints. Population endpoints were
computed by LP using the true observable probabilities. The nominal level
is 95%. Every direct call returned a finite ordered interval. Rates of
100% mean zero misses observed in this simulation.

| Design | Total n | Mean width CP / KL | Coverage CP / KL | Median ms CP / KL |
|---|---:|---:|---:|---:|
| Randomized trial | 1,000 | 0.186 / 0.225 | 99.9% / 100% | 0.25 / 0.31 |
| Rare outcome | 1,000 | 0.021 / 0.035 | 100% / 100% | 0.25 / 0.28 |
| Strong IV | 1,000 | 0.474 / 0.499 | 100% / 100% | 0.46 / 0.53 |
| Binding IV inequality | 1,000 | 0.932 / 0.959 | 100% / 100% | 0.48 / 0.55 |
| Observational | 2,000 | 0.579 / 0.598 | 100% / 100% | 0.92 / 1.04 |
| Factorial | 2,600 | 0.685 / 0.712 | 100% / 100% | 0.90 / 1.05 |
| Fused | 4,600 | 0.300 / 0.383 | 100% / 100% | 1.45 / 1.78 |

The randomized trials have 500 units per arm and risks (0.25, 0.65) or
(0, 0.002). The IV designs condition on two fixed instrument arms of size 500.
The last three rows use the population of the [factorial example](../examples/factorial_projection.py)
with the observational tree ordered A,B,Y and experimental arm sizes
500, 600, 700, 800. The fused population interval for P(Y(1,B)=1) is
[0.58225, 0.71725]. These are discrete affine models. Arbitrary nonlinear
causal constraints may destroy convexity.

## Calibration and computation

Let d be the sum of the number of cells minus one per table, counting all
prespecified cells including zeros. CP uses tail error 0.05/(2d) for each
conditional binary split. KL uses the single region

    S(q) = sum_s n_s KL(empirical_s || model_s(q)) ≤ c.

For independent multinomial samples of fixed sizes, multiply the moment
generating function bounds in [Agrawal, Theorem I.3](https://arxiv.org/pdf/1904.02291)
to obtain E exp(t S) ≤ (1−t)^(-d) for 0 ≤ t < 1 at the true distribution.
Optimizing the Chernoff bound gives c > d solving
c − d − d log(c/d) = log(20). For fusion d = 11 and c = 21.227.
This is a conservative finite-sample calibration. It does not establish a
width ranking for every possible multinomial region. Avoid using this product
argument for overlapping samples without a dependence justification.

Both direct methods use Clarabel on the same response-type matrices, alternating
timing order and counting both endpoints, confidence constraints and solver setup.
The KL epigraph uses one exponential cone per positive empirical cell. Unseen
cells retain free model mass subject to normalization. Times exclude simulation,
precomputation of the graph maps and cutoff, and AutoBounds process startup.

For the first 30 samples per design, an independent HiGHS implementation
solved CP by two LPs and KL by tangent cuts on the separable terms
k log(k/u) + u − k where k is the observed count and u the fitted count.
The terms sum to S by normalization. Each relaxation gives outer bounds.
The stopping tolerance was 0.0001 on excess S. All 210 checks met it.
Fusion required a median 26 LP solves for KL and took 80.16 ms versus
3.11 ms for CP. All KL endpoint differences from the direct solver were
below 0.000002. These are floating-point comparisons.

## Reproduction

Use an environment with SciPy and Clarabel (tested with Clarabel 0.11.1).
The benchmark adds no runtime dependency to AutoBounds.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m examples.kl_projection_comparison
python -m pytest tests/test_kl_projection_comparison.py
```

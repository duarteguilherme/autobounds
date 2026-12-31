# Validation of marginal response tables

The main question is whether the smaller tables preserve feasible bounds,
including cases with no overlap. The validation runner compares explicit
`response_formulation="full"` and `"marginal"` on the same generated problem.
It rejects an unexpected fallback to full enumeration. Tests above the
automatic selection threshold also compare the default with full enumeration.

## Reproduce the run

From the checkout, with PySCIPOpt available, run

```bash
PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1 python -m examples.validate_marginals \
    --cases 3000 --jobs 10 --seconds 0.4 --retry-seconds 1 \
    --output marginal-validation.jsonl
```

The runner returns a nonzero exit status for any incomplete or failed direct
comparison, even if diagnostics recover the expected result. The JSON Lines
output retains the graph, sizes, query, restriction, seed and all solver
attempts. Each endpoint pair lists the minimum first. Reproduce an individual
case by adding `--start 716 --cases 1` in place of `--cases 3000` and choosing a
different output path. Timing and solver statuses can vary by machine.

Run `python -m pytest -q tests/test_validate_marginals.py` for a short regression
suite with exact comparisons, including solver diagnostics and threshold tests.

## Design

Each seed chooses an ordered graph with two to four observed variables, two
to five levels per variable and a partition into independent districts. Each
district with multiple nodes has one unrestricted common latent cause. All
nodes descend from the first node A, except A itself. The full response count
is capped at 256 to keep the reference tractable.

Independent finite latent draws specify deterministic functions within each
district. The runner enumerates these draws with integer weights, producing
exact rational observational probabilities and a known attainable effect.
In sparse cases it fixes natural A at zero while retaining other treatment
levels for interventions. It generates joint events across worlds, contrasts,
weighted sums and conditional probabilities. Restrictions include equalities,
inequalities and impossible events. To construct infeasible cases the runner
excludes a positive observed event or all potential outcomes under one
intervention.

Three checks address different failure modes.

1. Expand marginal event factors into full response types and compare every
   monomial and multiplicity for each data cell and query component.
2. On feasible cases assign the generating distribution to each formulation,
   including the marginal table cells. Check eliminated zeros and evaluate
   every compiled constraint with rational arithmetic. This check certifies
   an attainable value. It cannot certify that an endpoint is sharp.
3. Solve both directions independently in native SCIP. For an optimal
   comparison require the two primal and two dual values at each endpoint
   to agree within an absolute spread of `1e-6` and contain the known value
   within tolerance. For contradictions require four infeasible statuses.

The direct run uses the sampled data formulation, SCIP feasibility tolerance
`1e-7` and valid objective limits of −1 and 3. Each direct solve has a
0.4-second budget. Diagnostic retries use automatic data equations and,
for conditional effects, add the equivalent equation with the observed
denominator. If a timeout remains, the last attempt substitutes linear
equalities into nonlinear terms using rational coefficients, retaining the
original linear rows and domains. It allows one second per endpoint and
reuses already optimal pairs from the automatic retry. These diagnostics
operate only in the validation runner.

## Results on seeds 0–2999

The run used SCIP 10.0, PySCIPOpt 6.0.0 and NetworkX 3.6.1. The sample
covered 197 distinct directed graph and district structures, 1,502 multilevel
cases and 1,098 sparse cases. All 54,086 event comparisons matched exactly.
Both models accepted all 2,021 feasible generating distributions exactly.

| Outcome per problem | Direct | After diagnostics |
|---|---:|---:|
| Matching optimal endpoints | 1,594 | 1,986 |
| Confirmed infeasible | 966 | 979 |
| Time limit | 414 | 35 |
| Solver error | 20 | 0 |
| Unexpected feasibility status | 5 | 0 |
| Endpoint spread above tolerance | 1 | 0 |
| Total | 3,000 | 3,000 |

The direct column counts each problem once. A solver exception or unexpected
status takes precedence over a simultaneous timeout. Seed 1158 was replayed
after fixing cancellation of terms in the diagnostic substitution code.

### Issues to investigate

- **False infeasibility.** On seeds 444, 716, 1863, 2052 and 2989, SCIP
  reported infeasibility on at least one marginal endpoint with explicit
  joint data equations despite an exact feasible assignment. Both
  formulations agreed after diagnostics. No false infeasibility appeared
  among the 1,487 direct cases using automatic data equations. This
  observation does not establish a general solver guarantee.
- **Conditional probabilities.** All 20 solver exceptions occurred on full
  enumeration with conditional objectives. On seed 2825 the full upper
  bound was 1.0000010262 versus 1 for the marginal model. The discrepancy
  exceeded the tolerance. All 21 comparisons agreed after diagnostics.
- **Unresolved bounds.** Of the 35 remaining timeouts, 23 affected only
  full enumeration, five only marginal tables and seven both. They are
  inconclusive for sharpness. Their seeds are

  ```text
  62 88 245 253 311 314 394 401 472 614 643 784 805 885 980 1042 1176
  1218 1289 1347 1385 1408 1425 1940 2099 2235 2271 2306 2383 2539
  2639 2699 2741 2761 2940
  ```

The results cover these finite designs. General latent networks with
within-district independence restrictions, missing observational cells,
and arbitrary polynomial restrictions are outside this generated sample.

## Overlapping latent roots

The separate `--overlap` design uses three or four nodes in a chain of
shared latent roots. Each node uses an independent noise and, after the
first node, the preceding noise. Adjacent responses can share randomness
while nonadjacent responses have disjoint latent parents. The witness check
also evaluates the auxiliary probabilities in the independence equations.

```bash
python -m examples.validate_marginals --overlap --include-auto --cases 150 \
  --jobs 3 --seconds 1 --output overlap.jsonl
```

For seeds 0–149, all three modes agreed directly on 97 optimal cases and
46 infeasible cases. Seeds 17, 24, 38, 83, 125 and 129 reached a time limit
in at least one solve. On seed 95 SCIP reported an LP error in full and
automatic modes. Explicit marginal mode certified both endpoints at 0.4.

Rerunning those seven seeds with `--start SEED --cases 1 --seconds 2
--retry-seconds 6` and the same overlap and automatic options gave matching
optimal bounds in all seven cases after diagnostics. The direct failures
remain relevant to solver performance. These checks compare the formulations
under the same response independence assumptions.

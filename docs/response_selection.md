# Automatic response selection

The default `response_formulation="auto"` makes two decisions. The first
precedes the query because constructing the full parser already enumerates
response functions. The second occurs when the declared constraints and
objective are available. Neither decision runs an optimization problem.

## Choosing a parser

For a variable with K levels and R parent configurations, the full parser
enumerates K^R functions. For each district it takes the product of these
counts. For a complete joint observation one entry per variable is fixed,
so the number of compatible full terms is the product of K^(R−1) over all
variables. This second count catches expensive products across small
independent districts.

For comparison, the initial estimate allows one K by K table of paired
responses per parent configuration, plus a variable, an equation and two
coefficients per output level. The estimate is the sum of R K (K + 4)
over the variables in the district. This is a heuristic for a two-world
query. The actual number of worlds and their overlap are unknown at this
stage.

AutoBounds requests marginal tables if a district exceeds its estimate
or the joint observation exceeds the combined estimate. Large powers are
compared before constructing them. The marginal parser is also requested
for variables above ten levels because the full parser uses single-digit
response codes. Both parsers support overlapping latent roots. Explicit
`response_formulation="full"` is available for named response strata.

## Planning tables for the declared events

Each event in the program specifies values of one or more response entries.
Entries appearing together in a district form a clique. Different connected
components can be planned independently. Their distributions can always be
extended to a joint distribution by taking a product, since no requested
event fixes entries across components within a district.

For each component the automatic marginal parser compares two exact options.

- A single joint table over the referenced entries.
- A tree of tables obtained by minimum fill-in, with agreement on every
  assignment to each overlap.

The compiler gives one unit of cost to each variable, equality and term
in the additional equations. A table with C cells needs C variables, one
normalization and C + 1 terms. An overlap with S assignments needs S rows
and one term per cell of each neighboring table. A partial event uses a
variable and an equation linking it to its matching cells in the smallest
covering table. An event fixing a whole cell uses that cell directly.

The compiler skips the joint option when its cell count alone rules it
out. It builds only the chosen tables. If the cheapest choices exceed
`max_parameters`, the compiler tries the smallest parameter counts among
the candidates before reporting a budget error. The procedure does not
search all tree decompositions or guarantee the fastest numerical solve.
Dense events can still require exponentially many cells.

`problem.response_formulation` names the parser. After `write_program()`,
`compile()` or `solve()`, `problem.last_response_plan` reports response
parameters before solver simplification. In marginal mode it also reports
the table count, cells, added equations and terms. The counts exclude the
original data and objective rows. The explicit `"marginal"` option retains
the reference tree construction with separate event variables.

## Overlapping latent roots

Consider `U -> A, U -> B, V -> B, V -> C` with independent roots U and V.
All three observed nodes belong to one district. The entire response
vector of A is independent of that of C. This matters even if data only
specify the pairs (A, B) and (B, C). If A and C both equal B almost surely
and A has probability 1/2 of being one, the model is infeasible.

For each connected component of the event graph, the compiler finds
maximal pairs of node sets whose latent parents are disjoint. It connects
all used response entries from both sides into a clique before tree
decomposition. One table then covers both vectors. Its joint probabilities
must equal products of the corresponding marginal probabilities. Checking
each entry separately would admit pairwise independent parity examples.

Every full solution satisfies these equations by marginalization. Conversely,
the overlap equalities allow the tables to be joined within each component,
including at zero probability. Each required product holds in a covering
table and hence in that joint law. Take the product of the component laws
and fix unused entries to constants. Each full independence follows because
its restriction in each component is either trivial or implied by a maximal
pair. This extension preserves every requested event and thus every
constraint and the objective. No positivity assumption is needed.

The equivalence is to the independence restrictions in the AutoBounds full
model. General latent networks may impose additional compatibility conditions
beyond those restrictions. Dense independent vectors can still require
exponentially many cells. The compiler checks the scope budget before
building the table and counts auxiliary marginal variables in
`last_response_plan`.

## Reproduce the comparison

```bash
PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1 python -m examples.benchmark_response_selection --repeats 9
PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1 python -m examples.validate_marginals \
    --include-auto --cases 3000 --jobs 10 --seconds .4 --retry-seconds 1 \
    --output response-selection.jsonl
```

The timing benchmark rotates the order of the strategies and checks primal
and dual endpoints against known values. It measures construction and
both native SCIP solves, excluding worker startup. The generated comparison
uses the [validation protocol](marginal_validation.md) with a third program
for each seed. It returns a nonzero exit code for any failed or unfinished
direct comparison, retaining diagnostic retries separately.

## Generated comparison on SCIP 10.1.1

The 3,000 cases used seeds 0 through 2999 and the same complete tables,
queries and assumptions for all three strategies. The full reference models
have at most 256 parameters by construction. The previous 4,096 rule would
have used full enumeration on all of them. The new selector chose marginal
tables for 310 cases.

The following counts are **individual endpoints** at the first attempt,
with a 0.4-second time budget per endpoint. The table counts only time limits
and solver errors. A completed solve can still fail the agreement check.

| Strategy | Unfinished or failed out of 6,000 | Out of 620 on the 310 changed cases |
|---|---:|---:|
| Full | 735 | 125 |
| Automatic | 624 | 15 |
| Marginal | 136 | 14 |

At the **problem** level, 1,591 problems gave matching bounds directly and 965
gave matching infeasibility certificates. The runner recorded 423 timeouts,
20 solver errors and one endpoint discrepancy on seed 2825. Its full upper
bound exceeded one by about 0.000001009. After diagnostic retries, 1,987
problems had matching primal and dual bounds and all 979 contradictions
were detected. The 34 remaining cases timed out and are inconclusive.
All 2,021 feasible generating laws satisfied the three compiled models using
exact arithmetic. The counts and timings can vary with hardware and load.

## Timing examples

Median milliseconds across nine repetitions with SCIP 10.1.1, including
construction and both native solves. All strategies matched the expected
primal and dual bounds. The sparse and dense examples use the same binary
outcome with an eight-level parent. The sparse event fixes two responses
and the dense event fixes all eight.

| Example | Full | Marginal requested | Automatic | Automatic variables |
|---|---:|---:|---:|---:|
| Backdoor | 9.45 | 9.06 | 9.88 | 21 |
| Front-door | 7.97 | 8.30 | 9.48 | 13 |
| Napkin | 34.03 | 31.33 | 29.39 | 43 |
| Two mediator levels | 12.59 | 9.30 | 12.56 | 65 |
| Three mediator levels | 65.46 | 15.47 | 15.09 | 83 |
| Four mediator levels | 462.88 | 32.34 | 28.82 | 175 |
| Five mediator levels | 3708.24 | 54.38 | 57.83 | 319 |
| Sparse | 19.89 | 7.52 | 6.58 | 5 |
| Dense | 20.63 | 16.17 | 14.69 | 257 |

These timings predate marginal support for overlapping roots. In this run
all three napkin columns used full enumeration. A subsequent single run with
the extension took 39 ms in marginal mode and 25 ms in automatic mode
(full enumeration). Both certified the effect of 0.30.

The three-level mediator and the eight-level parent show where the original cutoff missed savings. For four and five mediator
levels the original selector already used the marginal parser. The new
planner reduced variable counts from 183 to 175 and 329 to 319 respectively.
On the five-level example the smaller program took slightly longer.

The added `overlap` example gives A a six-level parent X in the overlapping
graph above. It fixes the probabilities of A(X=5)=1 and C=1 at one half
each. Both endpoints of the joint event must be 0.25. In one run, automatic
mode used 9 variables and took 7 ms. Full enumeration used 327 variables
and took 2.84 seconds. With ten levels and X=9 the full minimization reached
its ten-second solver limit. Automatic mode certified both bounds in 11 ms.

## Future work on automatic selection

The automatic selector could improve on small nonlinear problems. In the
3,000-case benchmark, 624 of 6,000 endpoint solves timed out or returned a
solver error on the first attempt with automatic selection, compared with
136 when requesting marginal tables. Program size alone can miss products
of probabilities that are expensive for SCIP to optimize.

A next step is to test whether the number and degree of nonlinear terms
help predict solve time. Evaluate any revised rule on fresh cases with the
same time budget, checking primal and dual bounds, infeasibility detection
and access to named response types.

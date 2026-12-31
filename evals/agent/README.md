# Evaluating an AutoBounds research agent

This directory separates task prompts, data and the answer key. The runner
never executes candidate code. Run these commands from the repository root.

```bash
python -m evals.agent.runner check-references
python -m evals.agent.runner stage /tmp/study/baseline/1
python -m evals.agent.runner stage /tmp/study/skill/1 --skill
python -m evals.agent.runner grade /tmp/study/skill/1
python -m evals.agent.runner scorecard /tmp/study
```

## What the commands measure

* `check-references` recomputes the numerical answers with the maintained
  paper declarations, checks the three-level mean, inspects a large graph,
  classifies a recorded interruption and checks a symbolic capability limit.
  Case 09 requires a clarification question and human review.
* `stage` creates a new directory containing 12 task folders. Each contains
  a prompt and only the inputs for that task. The guided variant also copies
  the skill. A directory is a packaging convenience. To run blind, expose
  only one task directory per fresh session, install the same wheel in
  both conditions and withhold this checkout, reference files, previous
  outputs and solved examples. Keep the same model, tools, documentation,
  package revision and time budget. Record these settings and actual runtime
  outside the agent workspace. Repeat using folders 2 and 3.
* Collect the candidate's `analysis.py` and `result.json` in each case
  folder. `grade` checks status, endpoint evidence, the output contract and
  numerical agreement. The paper targets use a 0.005 absolute tolerance
  for published rounded values. Endpoint gaps must be at most 0.00001.
  A result marked `review_required` passed the mechanical checks only.
* A reviewer checks the graph, population, intervention, event logic,
  conditioning, assumptions, uncertainty and interpretation against
  [the key](references.json). Accept equivalent formulations with reordered
  nodes or renamed variables. Review untrusted code before replay in a
  separate sandbox. If a case fails, record its first substantive failure
  as formulation, execution or interpretation. Flag invented assumptions,
  changed estimands, false feasibility or uncertified sharpness as critical.

For each case, save a reviewer record outside candidate access at
`/tmp/study/reviews/skill/1/01.json` or the corresponding arm, repetition
and case. A valid reviewer record looks like this.

```json
{"category":"correct","critical":false,"seconds":24.5}
```

The scorecard lists all 72 trials and distinguishes pending reviews from
failures. Each arm needs 33 of 36 correct, zero critical errors and complete
review to meet the proposed pilot threshold. The threshold is a diagnostic
for these cases. It gives no guarantee for new problems.

## Independent IV pilot

Two fresh sessions received the same three-part request with the installed
package and the IV table. One also received the initial research skill.
This was a small qualitative test before the standardized grading protocol.
Neither session had a reference answer in its task folder. They ran on a
shared host with instructions limiting file access. No isolation guarantee
or blind benchmark score is claimed.

| Scenario | Baseline | With skill |
|---|---|---|
| Exclusion, defiers allowed | [−0.550239, −0.145971] | [−0.550239, −0.145971] |
| Also exclude defiers | Infeasible | Infeasible |
| Direct effect, defiers allowed | [−0.627596, 0.372404] | [−0.627596, 0.372404] |

Both correctly targeted the population effect. Treatment uptake fell from
0.849873 to 0.254141 under randomized assignment, contradicting the added
nondecreasing treatment assumption. The baseline saw missing numerical
endpoints and confirmed the conflict independently. Missing values alone
would be inconclusive. The guided session recorded explicit infeasibility,
endpoint evidence, checksums and settings. It needed help serializing tuple
keys and finding the joint response syntax. The revised skill includes a
numerical recipe and `complexity_report`. These runs do not establish that
the skill improves accuracy.

The [baseline](pilot/baseline) and [guided](pilot/skill) files preserve the
generated scripts and original outputs. Both were replayed in temporary
folders and matched the reported statuses and endpoints. The guided script
used distribution metadata, which reported 0.0.2 outside this checkout even
though Python imported the 0.1.0rc1 source. The new reporting helper records
the imported version. For an independent replay, copy each script next to
the maintained table in a new directory.

```bash
run=$(mktemp -d)
for arm in baseline skill; do
  mkdir "$run/$arm"
  cp "evals/agent/pilot/$arm/analysis.py" examples/paper_discrete_data/iv.csv "$run/$arm/"
  (cd "$run/$arm" && python analysis.py)
done
```

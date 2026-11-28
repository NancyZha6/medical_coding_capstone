# B1 / B2 development experiments — 2026-11-26

This is a new experiment package. Existing V1/R1 files and results are inputs;
the launcher does not edit them. Do not place clinical data in this directory.

## Purpose and comparisons

The paired V1/R1 diagnostics found both candidate-retrieval losses and evidence
checks that rejected useful edits or accepted quotations that did not establish
the actual code. These experiments separate those changes:

| Variant | Auditor | Retrieval / Controller | Additional evidence check |
| --- | --- | --- | --- |
| Frozen V1 | Historical V1 | Historical V1 | Historical V1 rules |
| R1 + recovery | Historical R1 | Historical R1 | Historical R1 Verifier |
| B1 | Reused, validated frozen V1 audit | New FY2022 retrieval; unchanged V1 Controller prompt/rules | None |
| B2 | Same audit as B1 | Exactly the applied B1 edits; Controller is not regenerated | New source-unit evidence check |

This is a **controlled experiment conditional on frozen V1 audits**, not a newly
timed full CLH + Auditor run. It isolates retrieval and checking changes while
saving audit and duplicate Controller calls. A future frozen end-to-end run
would need its own cost measurement. Improvement is not assumed in advance.

Only development is supported: **355 evaluated ICD-10-CM notes, 183 admissions,
178 patients**. The first two development notes form an execution pilot. Pilot
scores do not select a policy, and partial-admission pilot metrics are labelled.
No validation/test experiment is launched.

## What changed

`retrieval.py` uses the existing pinned official FY2022 bank and descriptions /
Alphabetic Index. It expands general abbreviations, preserves numeric type and
stage qualifiers, ranks exact Index/main-term matches, and reduces crowding by
encounter-code siblings. It returns at most eight candidates; retrieval does not
authorize a diagnosis or final code. Default/main-term candidates still require
Controller selection and, for B2, evidence checking. Query expansions and scores
are saved. There are no patient-specific or gold-derived code mappings.

`evidence.py` gives B2 the entire same evaluated note, split into immutable source
units with exact offsets. The LLM selects unit IDs; software creates quotations.
The check requires a documented diagnosis/history/status and examines required
code attributes, uncertainty, temporality, experiencer and independent reasons
for deletion/replacement. PMH is not automatically treated as resolved disease.
Unknown optional details do not invalidate an unspecified/default code when the
supplied official convention permits it. Index references are owned by code.
Excludes2 alone does not justify removing a code.

The requested attribute map is a documented heuristic over official descriptions,
not a complete ICD ontology. Correct source offsets prove provenance, not medical
correctness; the LLM can still misjudge evidence. Failed evidence checks defer
the whole edit. Unapplied B1 edits cannot become newly enabled by B2. The original
V1 transaction validator is reapplied after deferrals.

## Frozen inputs and settings

- Model: `qwen38-27b`, root `/netapp3/raw_data3/share/llm_public_host/Qwen3.8-27B`.
- `enable_thinking=false`, temperature 0, top_p 1, seed 1, no streaming.
- Same evaluated note text; no extra admission notes, truncation, gold labels or
  previous gold-error analyses are supplied to agents.
- Server context 65,536; prompt is tokenized before every request, 64-token
  safety reserve. Output is capped to the remaining context.
- B1 Controller: unchanged V1 initial 4,096, maximum 16,384 output tokens,
  at most three recorded attempts per note, counting resumes; output increases
  only on truncation. A validated response missing its stage pointer requires
  inspection instead of another generation.
- B2: one evidence request per changed note, maximum 16,384 output tokens.
  No evidence request when B1 applied no semantic edit.
- HTTP/read-timeout requests with unknown completion are not automatically
  duplicated. Failed stored records require inspection, not endless retries.
- Source pins in `release.json` cover this package and its existing dependencies,
  including prompts and official reference. Any mismatch stops preparation.
- V1 cached audits are validated against note text, identifiers, baseline codes,
  prompt/generation settings, source hashes and the original V1 schema. Only
  known-code decimal formatting / repeated evidence-ID normalization is allowed.

The defaults in `study.py` point to the previously used baseline file, fixed
patient manifest, notes parquet, V1 canonical development view, and both original
V1 audit ledgers. These files must remain available on the server. Preparation
checks the frozen baseline projection and manifest before sending any inference.

## Upload and launch

From the Mac, upload the tarball supplied alongside this package:

```bash
scp /Users/yuhelin/Documents/ChatGPT/Capstone/clh_b1_b2_experiment_only_20261126.tar.gz \
  yz705@dope-gpu2.partners.org:~/
```

In the already connected idle server shell:

```bash
cd /scratch/yz705/projects/CLH_reproduction
test ! -e clh_refinement_b_20261126 &&
tar -xzf "$HOME/clh_b1_b2_experiment_only_20261126.tar.gz" &&
.venv/bin/python -c 'from clh_refinement_b_20261126.study import release; release(); print("Source pins verified")' &&
.venv/bin/python -m pytest -q clh_refinement_b_20261126/tests
```

Before launch, separately start the two model API services. The defaults are
`http://127.0.0.1:6546/v1` (B1) and `http://127.0.0.1:6547/v1` (B2), both serving
the specified model with at least 65,536 context. The experiment launcher checks
only API availability, model identity and context. Hardware/service setup is an
external prerequisite, and hardware selection is not part of this package.

After those checks pass and both APIs are available, launch **once**:

```bash
tmux new-window -t clh_benchmark -n b-study \
  'cd /scratch/yz705/projects/CLH_reproduction && bash clh_refinement_b_20261126/launch.sh'
```

B2 consumes completed B1 notes as they arrive, so the branches overlap but have
a real producer/consumer dependency. One sequential worker per service. The
launcher creates experiment worker windows automatically. Alternative endpoints
can be passed through the `B1_URL` and `B2_URL` environment variables; they are
saved in the study configuration. No service is started or stopped by this package.

If both pilot branches complete and account for usage, full development starts
automatically; otherwise the launcher stops. A failure in one branch does not
kill an already active request in the other branch. Inspect both logs.

## Results, progress and costs

The study root is recorded in `/scratch/yz705/clh_b1_b2_latest_path.txt`:

```bash
STUDY=$(cat /scratch/yz705/clh_b1_b2_latest_path.txt)
tmux list-windows -t clh_benchmark
tail -n 12 "$STUDY/development/b1/console.log"
tail -n 12 "$STUDY/development/b2/console.log"
```

Use `pilot` instead of `development` while the pilot is running. Per branch:

- `records/`: decisions, candidates, audit, applied/deferred changes and hashes.
- `attempts/`: immutable raw API responses and all recorded usage, including failures.
- `stages/`: validated stage resume references; `sessions/`: wall and waiting time.
- `predictions.json`, `summary.json`, `console.log`, `exit_code.txt`.

`development/evaluation/metrics.csv` and `evaluation.json` compare baseline,
validity-only, V1, R1, B1 and B2 on identical notes and admission unions. Primary
metrics: **micro-F1, macro-F1, precision, recall**. Gold is read only by this
separate evaluator. All methods/gold use the same known-FY2022 formatting; unknown
codes remain in evaluation. Macro excludes TN-only labels. Original CLH monitor
results are also stored, with any label-universe differences explicitly listed.

```bash
cat "$STUDY/development/evaluation/metrics.csv"
python -m json.tool "$STUDY/development/b1/summary.json"
python -m json.tool "$STUDY/development/b2/summary.json"
python -m json.tool "$STUDY/study_costs.json"
```

`study_costs.json` is written when the coordinator exits. It counts actual new
pilot + full-development requests once across both branches and historical shared
Auditor costs once per unique note. Branch summaries additionally show attributable
cost: B1 = historical Auditor + new Controller; B2 = shared Auditor + shared B1
Controller + new evidence. **Do not add these two attributable totals**: shared
stages would be counted twice. Baseline CLH and earlier R1/gold analysis costs are
not part of the new experiment expenditure. New API costs for repeated pilot notes
are included, since these requests really happened.

Coordinator elapsed time includes preparation, pilot, full development, waiting
and evaluation after server startup. Parallel worker wall times overlap and must
not be summed as study elapsed time. Branch summaries separate upstream waiting.
Historical Auditor API seconds are not fresh end-to-end wall time.

## Interrupted work

Do not rerun `launch.sh` to resume an existing study: it would create another study.
Successful saved records/stages are reused only in their original directory.
If there are no failed/ambiguous records, a stopped branch can be resumed with:

```bash
tmux new-window -t clh_benchmark -n b1-resume \
  "cd /scratch/yz705/projects/CLH_reproduction && bash clh_refinement_b_20261126/worker.sh '$STUDY/development' b1"
tmux new-window -t clh_benchmark -n b2-resume \
  "cd /scratch/yz705/projects/CLH_reproduction && bash clh_refinement_b_20261126/worker.sh '$STUDY/development' b2"
```

After both workers finish, run the separate evaluator if the coordinator stopped:

```bash
.venv/bin/python -m clh_refinement_b_20261126.study evaluate --study-dir "$STUDY/development"
```

Failed/ambiguous attempts must be examined before a recovery policy is chosen.
No claim of success is made for fallback records, and evaluation refuses to label
an incomplete run as complete. No result or protected clinical input belongs in
the GitHub source commit.

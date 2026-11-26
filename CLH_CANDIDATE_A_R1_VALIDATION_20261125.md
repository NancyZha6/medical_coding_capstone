# Frozen Candidate A R1 validation, with status-triggered audit recovery

This is a new validation entry point. It does not edit the original development
R1 package, its prompts, the recovery script, V1, or existing results. It never
starts/stops model servers, allocates GPUs, creates tmux windows, or runs test.
Only full validation is permitted: **121 evaluated notes / 59 admissions /
59 patients** from the existing fixed patient-level manifest. Individual-note
inputs are retained; admission predictions/reference codes are unions at evaluation.
Extra notes from the same admission are not admitted.

## Files and dependencies

- `run_clh_candidate_a_r1_validation_20261125.py`: prepare, preflight, run/resume,
  predetermined recovery selection and total accounting.
- `clh_candidate_a_r1_validation_evaluate.py`: separate offline gold-aware
  evaluation and matched frozen-V1 validation comparison.
- `clh_candidate_a_r1_validation_20261125.sources.json`: 30 pinned
  source/prompt/FY2022-reference files, including the two new entry points.
- `diagnostics_tests/test_candidate_a_r1_validation.py`: synthetic and mocked
  tests; no live inference. Real-cohort offline preparation is separately checked.
- Existing dependencies: `clh_refinement/`, `clh_refinement_v2a_r1/`,
  `clh_candidate_a_r1_recovery.py`, selected `gold_error_analysis/` utility
  modules, and its pinned official FY2022 bank. No new Python package is required
  beyond the environment already used for development and recovery.

The runtime loads only note text, IDs and baseline predicted codes. Gold fields
do not influence configuration, recovery selection or model requests. The
baseline projection hash and full patient manifest SHA are checked before any
request. Runtime V1 comparison preflight reads only config/case membership,
notes and baseline predictions. Gold comparison occurs only after inference.

## Fixed clinical and generation policy

Base phase uses the same R1 Auditor/Controller/Verifier and prompt files:
`clh_refinement_v2a_r1/prompts/{auditor,controller,verifier}.txt`.
Model `qwen38-27b`, root `/netapp3/raw_data3/share/llm_public_host/Qwen3.8-27B`,
endpoint `http://127.0.0.1:6546/v1`, server context >=65,536,
thinking=false, temperature=0, top_p=1, seed=1, concurrency=1.
Official FY2022 ranking and candidate limit=8 are unchanged.

- Base Auditor: initial 4,096, maximum 30,000 output tokens, at most four attempts.
- Controller: initial 4,096, maximum 16,384, at most three attempts.
- Verifier: maximum 16,384, one generation per note across resumes.
- Every generation is capped by actual context minus the complete prompt and a
  64-token margin. Notes are never truncated. Timeouts and ambiguous requests are
  not silently duplicated.
- A full base pass is required before selecting recovery records. Only records
  whose failure is confirmed Auditor-only `truncated` / `finish_reason=length`
  qualify. Selection never depends on labels, FP/FN or a metric.
- Recovery uses the exact successful development recovery implementation:
  bounded Auditor schema plus concise prompt appendix, 16,384 initial / 30,000
  maximum / two attempts. Original clinical validators, routing, retrieval,
  Controller and Verifier are unchanged. One-shot Verifier is not reset after an
  unsuccessful verifier request. No truncated JSON is accepted or fabricated.
- Other failures remain explicit baseline fallbacks; no cases are excluded.
  A recorded unsuccessful recovery is inspected before any further generation.
  No policy is relaxed to force a zero-failure result.

This evaluates **R1 with a frozen failure-triggered bounded-audit recovery**,
not bounded audit for every note, and not the original V1. Existing development
results combine 354 original successes and one targeted recovery; they were not
replaced by a fresh all-note run of the compact schema. The validation entry
point preserves that policy distinction.

## Upload from a Mac shell

```bash
scp /Users/yuhelin/Documents/ChatGPT/Capstone/clh_candidate_a_r1_validation_20261125.tar.gz \
    /Users/yuhelin/Documents/ChatGPT/Capstone/clh_candidate_a_r1_validation_20261125.tar.gz.sha256 \
    yz705@dope-gpu2.partners.org:/scratch/yz705/projects/CLH_reproduction/
```

## Install in the existing idle server tmux shell

```bash
cd /scratch/yz705/projects/CLH_reproduction
sha256sum -c clh_candidate_a_r1_validation_20261125.tar.gz.sha256 &&
tar --keep-old-files -xzf clh_candidate_a_r1_validation_20261125.tar.gz &&
.venv/bin/python -m pytest -q diagnostics_tests/test_candidate_a_r1_validation.py
```

Source checks stop if the installed development/recovery dependencies differ.
Do not edit saved hashes to bypass a mismatch. Old packages and results are not
included in this upload and are not overwritten.

## Prepare then run full validation

```bash
R1_VAL=$(mktemp -d /scratch/yz705/clh_candidate_a_r1_validation_XXXXXXXX)
printf '%s\n' "$R1_VAL" > /scratch/yz705/clh_candidate_a_r1_validation_latest_path.txt
printf 'Validation results: %s\n' "$R1_VAL"

.venv/bin/python run_clh_candidate_a_r1_validation_20261125.py prepare \
  --output-dir "$R1_VAL" &&
.venv/bin/python run_clh_candidate_a_r1_validation_20261125.py run \
  --output-dir "$R1_VAL"
```

`prepare` is offline and must show validation 121/59/59. Its 121 `not_run`
notes and zero recorded tokens are expected before generation; these are not
121 failed attempts. `run` performs preflight, base inference, any eligible
recovery and separate final evaluation in that order. A complete result has
completed_notes=121, failed_or_incomplete=0, accounting_complete=true and
unfinished_sessions=0. Completion is validator/execution success, not independent
clinical adjudication or a guarantee of metric improvement.

Default baseline/notes/manifest paths are the same as development. Existing V1
comparison path is:

```text
/scratch/yz705/clh_refinement_validation_v1_2NOiN8r1/recovery/combined_canonical
```

The driver checks its runtime inputs before inference and checks identical
notes/baseline/gold and complete membership during evaluation. If files have
been moved, use `--v1-view-dir` and/or `--predictions`, `--notes`, `--manifest`;
repeat those same path options on each invocation. Patient assignment, model,
clinical budgets and candidate count cannot be changed through this CLI.

## Progress, resume and results

Progress prints one note ID and status when each note finishes. From an
existing idle second server shell, a read-only progress count is:

```bash
R1_VAL=$(cat /scratch/yz705/clh_candidate_a_r1_validation_latest_path.txt)
.venv/bin/python - "$R1_VAL" <<'PY'
import json
import sys
from pathlib import Path
p = Path(sys.argv[1])
for name in ('base', 'recovery'):
    rows = [json.loads(f.read_text()) for f in (p/name/'records').glob('*.json')]
    print(name, 'saved=', len(rows), 'successful=', sum(r['status']=='ok' for r in rows))
PY
```

No need to create another window merely to start the run. SSH disconnection
does not stop a process inside tmux. After reconnection, resume the *same*
output directory using the unchanged `run` command. Successful stages/records
are reused; a completed phase does not accrue another idle inference session.
Inspect ambiguous transport, unsupported failures, or failed recovery before
trying further generation. A failed run returns nonzero and retains all costs.

```bash
R1_VAL=$(cat /scratch/yz705/clh_candidate_a_r1_validation_latest_path.txt)
.venv/bin/python run_clh_candidate_a_r1_validation_20261125.py run \
  --output-dir "$R1_VAL"
```

Files under the new output directory:

- `validation_protocol.json`: fixed recovery/selection/evaluation policy,
  source release hash and V1 runtime input fingerprints.
- `base/`: frozen R1 config/runtime cases, three prompt snapshots, attempts,
  successful stages, records, sessions and base-only summary.
- `recovery/`, if needed: separate checkpoints, modified Auditor prompt snapshot,
  structural base diagnostics and all new attempts. Original successes untouched.
- `predictions.json`: full validation note predictions with IDs/status/source
  and source-record hash; no gold fields.
- `summary.json`: current combined cost/completion. Includes all recorded failed
  base and recovery attempts. Prompt and completion tokens are reported separately;
  completion already includes reasoning, so it is not added again.
- `evaluation/evaluation.json`, `metrics.csv`: note/admission metrics, original
  CLH monitor and matched V1 comparison. Known FY2022 code identities get identical
  formatting for every variant and gold; unknown codes are retained. Macro-F1
  excludes TN-only labels. Any CLH-universe disagreement is reported explicitly.
- `evaluation/canonical_evaluation_inputs_private.json`: private gold-bearing
  evaluation rows; do not upload this or clinical runtime files to GitHub.
- `validation_summary.json`: final four main admission-level metrics, paired
  changes versus V1, token totals, inference time and evaluation location.

Costs exclude original CLH baseline generation, development, pilots, gold error
analysis, service startup and idle gaps. Preflight tokenization and offline
evaluation are separate from recorded inference-session time. Missing API usage
is flagged, not silently treated as zero. Report/resume never launches V1 again.

```bash
.venv/bin/python -m json.tool "$R1_VAL/validation_summary.json"
```

`report` can generate an explicit offline partial evaluation if the run failed;
partial outcomes retain baseline and are not called complete. An unchanged
existing report is reused. Changed results need a fresh `--evaluation-dir`,
not overwriting a previous report. No runtime agent sees these evaluation labels.

## Selection and reporting

Keep this as one prespecified candidate comparison with V1. Primary metrics are
admission-level micro-F1, macro-F1, micro-precision and micro-recall; note metrics
are supplementary. Report tokens/time/failed attempts alongside quality.
Do not assume validation must score lower than development or automatically
promote R1 because it has a verifier. Test is not accessed or run here. Freeze
the chosen model/prompts/tools/budgets/failure policy/evaluation before final test.
Retain the prior retrospective-split exposure disclosure in the final report.

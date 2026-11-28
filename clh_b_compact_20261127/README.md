# Compact JSON recovery and B1/B2 validation — 2026-11-27

This independent package preserves all earlier source versions and results.
The workflow is fixed before validation: recover the remaining development
execution failures, print full development metrics, then run both validation
branches concurrently. It never launches test inference or selects a policy
based on a validation score.

## Execution order

1. Read the frozen original development study and first successful recovery.
   Preserve 353 successful predictions, including their original record hashes.
   Recover only notes still marked as truncated, without rerunning B1.
2. Require the actual B2 service configuration to report `backend=xgrammar` and
   `disable_any_whitespace=true`. This is checked through the loopback
   `/server_info?config_format=json` API before any generation is sent. The
   service needs `VLLM_SERVER_DEV_MODE=1` to expose that diagnostic endpoint.
   Only structured-output settings are saved; environment diagnostics are not.
3. Keep the full evaluated note, existing clinical prompt, schema, code-specific
   evidence validation and atomic edit application. Bounded 16K/32K budgets and
   length-triggered issue splitting are retained. No request-level whitespace
   pattern is used as a substitute for the verified engine setting.
4. After all 355 development notes succeed, evaluate the matched 183 admissions
   and immediately print admission-level micro-F1, macro-F1, precision and recall.
   The report also includes note-level metrics and baseline, validity-only, V1,
   B1 and B2 comparisons. Incomplete inference cannot pass this gate.
5. Prepare the fixed validation cohort: 121 evaluated notes, 59 admissions,
   59 patients. Reuse frozen, validated V1 validation audits and record their
   original historical costs. No new Auditor generation is silently omitted.
6. Start B1 on the existing `6546` service and B2 on `6547`. Each service has one
   sequential worker. B2 consumes completed B1 records as they arrive, sharing
   the exact Controller outputs. This overlaps computation while preserving the
   real producer/consumer dependency.
7. After both branches complete every validation note and account for all new
   API usage, print and save the complete validation comparison.

The compact engine setting changes JSON formatting, not the clinical evidence
rules. Development remains an explicitly mixed execution-policy cohort: earlier
successes plus bounded length recovery plus final compact-format recovery.
Validation B2 uses the verified compact-format policy throughout. Disclose this
execution-policy difference; it is not a homogeneous rerun of development.

## Gold isolation and evaluation

The fixed patient manifest keeps every patient's notes/admissions in one split.
Runtime inputs contain identifiers, the single evaluated note, baseline codes
and validated historical audits. Reference labels and previous gold-error
analyses are not supplied to either runtime agent. Only the separate evaluator
reads labels, after inference. Admission predictions and references are unions
over the identical evaluated note set. No additional admission notes or code
ordering requirements are introduced.

Known FY2022 formatting is applied equally to every variant and gold. Unknown
predictions remain in evaluation. Macro-F1 excludes TN-only labels. The existing
CLH monitor is also run and any label-universe differences are explicitly saved.
Four primary metrics are micro-F1, macro-F1, precision and recall. Runtime does
not inspect gold or optimize these metrics during inference.

## Dependencies

Existing frozen server project components are required:

- `clh_refinement`, `clh_refinement_recovery`, `clh_refinement_v2a_r1` references;
- `gold_error_analysis` and the pinned FY2022 reference bank;
- unchanged `clh_refinement_b_20261126` package;
- unchanged `clh_b2_recovery_20261126.py` first-recovery runner;
- original development study, first recovery, baseline predictions, evaluated
  notes parquet, fixed patient manifest, and V1 validation canonical view.

The validation original audit ledger locations are read from the existing V1
validation recovery configuration, not guessed from directory names. Preparation
compares note text, identifiers, baseline codes, prompt/generation settings and
official reference provenance before accepting cached audits.

The service must already be running. This package contains no GPU detection,
server start/stop, process killing or service restart code. The optional local
server startup helper is outside the Git repository and outside the tarball.

## Install and launch once

```bash
cd /scratch/yz705/projects/CLH_reproduction
tar -xzf "$HOME/clh_b_compact_workflow_20261127.tar.gz"
.venv/bin/python -m pytest -q clh_b_compact_20261127/tests
.venv/bin/python -c 'from clh_b_compact_20261127.common import release; release(); print("Source pins verified")'
```

After the model services are ready, confirm the effective B2 configuration:

```bash
.venv/bin/python - <<'PY'
import httpx
from clh_b_compact_20261127.common import assert_compact
response=httpx.get('http://127.0.0.1:6547/server_info?config_format=json',timeout=15)
response.raise_for_status()
print(assert_compact(response.json()))
PY
```

Then launch the coordinator once from an idle server shell:

```bash
RUN_ROOT=$(mktemp -d /scratch/yz705/clh_b_compact_workflow_XXXXXXXX)
printf '%s\n' "$RUN_ROOT" > /scratch/yz705/clh_b_compact_workflow_latest_path.txt
tmux new-window -t clh_benchmark -n compact-flow \
  "bash /scratch/yz705/projects/CLH_reproduction/clh_b_compact_20261127/launch.sh '$RUN_ROOT'"
```

The launcher automatically includes the stopped whitespace trial as a cost-only
ledger if its latest-path file exists. It does not reuse its ambiguous requests
as successful predictions. First recovery remains the prediction source for
preserved successes. API identities/context are checked; B2 also checks that its
service has no running or waiting requests before using it.

## Outputs and progress

```bash
RUN_ROOT=$(cat /scratch/yz705/clh_b_compact_workflow_latest_path.txt)
tail -n 30 "$RUN_ROOT/console.log"
```

- `workflow_state.json`: phase, completion/stopping reason and coordinator wall.
- `development/records`, `attempts`, `stages`, `sessions`: new recovery only.
- `development/predictions.json`: all 355 combined note predictions and statuses.
- `development/summary.json`: preserved successes, new and historical costs.
- `development/evaluation/metrics.csv`, `evaluation.json`: complete development.
- `validation/config.json`, `audit_cache.json`, `audit_provenance.json`,
  `shared_audit_cost.json`, prompt snapshots and runtime cases.
- `validation/b1` and `validation/b2`: separate records, API ledgers, validated
  stages, sessions, predictions, summaries, console logs and exit codes.
- `validation/evaluation/metrics.csv`, `evaluation.json`: complete validation.

```bash
tail -n 12 "$RUN_ROOT/validation/b1/console.log"
tail -n 12 "$RUN_ROOT/validation/b2/console.log"
cat "$RUN_ROOT/development/evaluation/metrics.csv"
cat "$RUN_ROOT/validation/evaluation/metrics.csv"
```

The two tmux worker windows are named `compact-val-b1` and `compact-val-b2`.
The coordinator stops if development is incomplete, a new request has unconfirmed
usage, validation preparation fails, or either validation worker exits nonzero.
Another already-active branch is not killed on failure.

## Cost and time interpretation

New requests, including failed attempts, are recorded per branch. Shared B1
Controller and cached V1 Auditor tokens are generated once and shown separately
from new B2 evidence costs. Do not sum B1/B2 attributable totals as expenditure.
Validation `actual_new_tokens` sums only its two new request ledgers.

Development costs include the original B2 run, first recovery, supplied stopped
whitespace trial and this final recovery. A Ctrl-C request may lack returned API
usage. Those attempts remain explicitly unknown; recorded totals are lower
bounds and `all_cost_accounting_complete` remains false. They are never assigned
zero or called complete. Missing historical cost does not invalidate complete
prediction metrics; new unconfirmed requests still stop execution. Server metric
snapshots remain supplementary evidence rather than invented API usage.

Worker sessions record active elapsed time and B2 upstream waiting separately.
Session sums exclude idle gaps between runs; overlapping B1/B2 wall times are
not whole-study elapsed time. Historical audit request seconds are not newly
measured end-to-end wall time. Pilot and original baseline CLH costs are excluded
from the stated new development/validation request totals.

Do not rerun the coordinator to resume: it refuses an existing workflow marker.
Successful branch records/stages can be reused in their original directories.
Use the development or validation worker CLI directly after checking the stopped
phase; failed or ambiguous attempts require inspection before further recovery.
Clinical inputs, identifiers and result artifacts belong outside the source
commit. Only source, tests, documentation and release hashes belong in GitHub.

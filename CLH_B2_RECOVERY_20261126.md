# B2 length recovery — 2026-11-26

The original development run saved 175 successful B2 notes and three failures
with `error_kind=truncated`. The worker stopped after its third failure, leaving
177 notes unprocessed. B1 completed all 355 notes. The failures are execution
failures, not evidence of incorrect clinical codes.

The original B2 client requested at most 16,384 output tokens, capped further by
available context, with one evidence attempt per changed note. It requested a
single JSON response covering every applied edit in a note. A large collection
of edits can produce an oversized response even with thinking disabled. The
observed `truncated` exceptions establish output-length exhaustion; exact actual
budgets and usage remain in the original attempt ledgers.

This independent recovery leaves the original package, release pins, B1 outputs,
175 successful B2 outputs, attempts and sessions untouched. Only original length
failures and unprocessed notes are eligible. Source fingerprints are frozen and
checked on resume; read locks exclude simultaneous original workers. Gold is
never used to select recovery cases or supplied to inference.

Recovery policy:

- Reuse B1 decisions without another Auditor, retrieval or Controller call.
- Keep the existing evidence prompt, schema and clinical validation rules.
- Prior truncated notes start with 32,768 output tokens; other notes start at
  16,384 and increase on a length response. Every request is capped to context
  minus the complete tokenized prompt and a 64-token safety margin.
- Each batch permits at most two recorded attempts. If a multi-issue response
  remains length-limited at its maximum feasible budget, split its issues into
  two smaller batches. Each batch sees the complete unchanged note. Cache each
  validated batch independently; do not repeat exhausted parent batches.
- Apply the original transaction validator once after assembling every issue's
  check. Replacement/deletion remains atomic; no partial malformed JSON is used.
- An exhausted single-issue response remains an explicit failure. API errors or
  other failures are not silently converted into accepted checks. No unbounded
  retries or unlimited-token requests are used.

This is an explicit **mixed execution policy**: original successful B2 notes plus
recovered notes. Report it as `b2_recovered`, not as a homogeneous fresh run of an
updated method. A future uniform-policy rerun would be a separate experiment.

## Deployment

Extract the recovery tarball into the existing server project. It adds only:

- `clh_b2_recovery_20261126.py`
- `run_clh_b2_recovery_20261126.sh`
- `diagnostics_tests/test_b2_recovery_20261126.py`
- this document

The frozen original `clh_refinement_b_20261126` package is required and unchanged.
Model service port 6547 is an external prerequisite. No hardware management or
model server start/stop logic is included.

```bash
cd /scratch/yz705/projects/CLH_reproduction
.venv/bin/python -m pytest -q diagnostics_tests/test_b2_recovery_20261126.py
curl -fsS --max-time 10 http://127.0.0.1:6547/v1/models
RECOVERY=$(mktemp -d /scratch/yz705/clh_b2_recovery_XXXXXXXX)
printf '%s\n' "$RECOVERY" > /scratch/yz705/clh_b2_recovery_latest_path.txt
tmux new-window -t clh_benchmark -n b2-recovery \
  "bash /scratch/yz705/projects/CLH_reproduction/run_clh_b2_recovery_20261126.sh /scratch/yz705/clh_b1_b2_wXz91k1l/development '$RECOVERY'"
```

Launch once. To resume an interrupted recovery, reuse the same output directory;
do not create a new one. A stored failed or ambiguous request requires inspection.
The wrapper records `console.log` and `exit_code.txt`. Evaluation runs automatically
only when all 355 combined notes succeed with complete token accounting.

## Results and costs

The recovery output contains `config.json`, new `attempts/`, validated `stages/`,
new `records/`, `sessions/`, combined `predictions.json` and `summary.json`.
`evaluation/metrics.csv` and `evaluation.json` compare baseline, validity-only,
V1, B1 and B2 recovered on identical development notes and admission unions.
R1 results remain in the original historical evaluation; this recovery report
does not regenerate R1. Four primary metrics are micro-F1, macro-F1, precision,
recall. Original CLH monitor output and any label-universe differences are also
stored. Full-cohort evaluation refuses an incomplete run.

`summary.json` separates new recovery tokens, original-plus-recovery B2 tokens,
actual new development-study tokens (B1 counted once), and attributable B2 tokens
including historical Auditor and shared B1. All original failed B2 attempts are
included. These attributable totals must not be summed across methods. Pilot
requests are explicitly excluded from these development totals and remain in
the original pilot ledgers. Worker session times are recorded without the idle
gap before recovery; overlapping B1/B2 wall times are not added as study elapsed
time. Clinical data/results must remain outside the source commit.

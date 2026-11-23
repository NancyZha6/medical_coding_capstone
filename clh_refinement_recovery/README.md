# Targeted recovery for the frozen CLH refinement development run

This package keeps `clh_refinement/`, all original records, and the original
evaluation unchanged. It is designed for the completed 355-note pass with 353
successful notes and two baseline fallbacks. It selects unsuccessful notes by
execution status, not by gold labels or coding performance.

## What the diagnostics established

- `110487_731463`: the Auditor exhausted 4,096, 8,192 and 16,384 output tokens.
  Recorded reasoning tokens are zero; the diagnostic found no duplicate
  evidence arrays. Recovery uses a 30,000-token audit budget, capped by the
  actual server context minus full input and a 64-token margin. An appended
  instruction requests concise explanations. No clinical text is truncated.
- `182380_477572`: the original complete Auditor response contains two repeated
  evidence IDs. Removing only those repetitions passes the unchanged full v1
  validator. Recovery reuses the earliest eligible response without another
  Auditor call. Its Controller is still run if the repaired audit has actionable
  issues. Original raw responses are never rewritten or fabricated.
- Some retrieved injury codes were returned without decimal points, for example
  `S12112A` instead of `S12.112A`. They are known valid FY2022 identities, but the
  CLH monitor ignores predictions whose strings are outside its lookup. The
  diagnostic found 52 note-code prediction occurrences outside that lookup in
  the original refined results. A **separate posthoc evaluation view** formats
  known FY2022 identities consistently across baseline, validity-filtered,
  refined predictions, and gold. It removes no unknown predictions. Raw results
  remain available, and all formatting changes are logged.

The latter is a code-formatting bug in the original retriever, not evidence
that those diagnoses are necessarily clinically wrong. After normalization,
some predictions may still be false positives; all are evaluated normally.
The package reports exact-set metrics alongside the actual original CLH
monitor. `metric_alignment.json` explicitly records any remaining differences
in micro-F1, macro-F1, precision, or recall; it does not silently discard codes
to force agreement.

## Files

- `core.py`: source fingerprint checks, narrowly scoped evidence-ID repair,
  and format-only combined evaluation view.
- `run.py`: targeted stage recovery, token/time accounting, resume and report.
- `tests/test_refinement_recovery.py`: synthetic/mock tests; no real model calls.

The package depends on the existing, unchanged `clh_refinement` and
`gold_error_analysis` packages and the same pinned official FY2022 reference
bank. It verifies the v1 code/prompt/reference fingerprints before generating.
Do not edit the original files to install this package.

## Upload

From a Mac terminal:

```bash
scp /Users/yuhelin/Documents/ChatGPT/Capstone/clh_refinement_recovery_20261118.tar.gz \
  yz705@dope-gpu2.partners.org:/scratch/yz705/projects/CLH_reproduction/
```

In the existing idle server/tmux shell:

```bash
cd /scratch/yz705/projects/CLH_reproduction
test ! -e clh_refinement_recovery && tar -xzf clh_refinement_recovery_20261118.tar.gz
.venv/bin/python -m pytest -q clh_refinement_recovery/tests

BASE_OUT=/scratch/yz705/clh_refinement_dev_v1_oIliT6Le
RECOVERY_OUT=$(mktemp -d /scratch/yz705/clh_refinement_recovery_XXXXXXXX)
printf 'Recovery results: %s\n' "$RECOVERY_OUT"
printf '%s\n' "$RECOVERY_OUT" > /scratch/yz705/clh_refinement_recovery_latest_path.txt

.venv/bin/python -m clh_refinement_recovery.run \
  --base-dir "$BASE_OUT" --output-dir "$RECOVERY_OUT" --dry-run

.venv/bin/python -m clh_refinement_recovery.run \
  --output-dir "$RECOVERY_OUT" --preflight-only &&
.venv/bin/python -m clh_refinement_recovery.run \
  --output-dir "$RECOVERY_OUT" &&
.venv/bin/python -m clh_refinement_recovery.run \
  --output-dir "$RECOVERY_OUT" --report-only --evaluate
```

The dry run should list the two unsuccessful note IDs, one reused audit, and
353 preserved successes. It makes no server requests. The preflight checks the
larger Auditor prompt and the known repaired audit's Controller prompt without
generation. The truncated note's Controller prompt is checked dynamically after
its new Auditor output is available. The same served model, root, thinking=false,
temperature=0, top_p=1, seed=1 and single concurrency are retained. The Controller
keeps the original 4,096 initial / 16,384 maximum output budget.

If both notes succeed, the combined summary should show 355 completed and zero
failed/incomplete notes. Success still means execution/validator acceptance,
not independent clinical verification. If a new failure occurs, inspect the
saved record and attempts before repeating a request. Ambiguous transport
requests are not automatically duplicated.

## Saved outputs

Under `RECOVERY_OUT`:

- `config.json`: frozen base fingerprints and recovery settings/prompts/code.
- `offline_audits/`: original-attempt path/hash, the duplicate-only patches and
  validated audit. Its original usage is already counted in the base run.
- `attempts/`, `stages/`, `records/`, `sessions/`: new API attempts and stage resume.
- `audit_normalizations/`: any duplicate-only repairs to new audit responses.
- `summary.json`: original 11,801,338 recorded tokens plus new recovery tokens;
  per-stage source totals and base/recovery time remain distinguishable.
- `combined_canonical/`: a derived full-cohort evaluation view, including
  source-record hashes, raw code lists, canonical code lists and
  `formatting_changes.json`. It is **not a new model runtime checkpoint**.
- `combined_canonical/evaluation/evaluation.json`: note/admission metrics and
  paired corrections/new FP/deleted TP for all 355 notes / 183 admissions.
- `combined_canonical/metric_alignment.json`: consistency of the four core
  exact-set and original CLH monitor metrics after format normalization.

Gold is loaded only when creating and evaluating this posthoc view; it is never
included in Auditor/Controller requests or used to choose edits, failures, or
offline repair candidates. The same formatting rule is applied to every variant
and reference code; it is not chosen case by case by comparing with gold.

Original successful records are copied into the derived view with source hashes;
their clinical decisions and original audit/tool/trace contents are preserved.
Only explicit code-format fields and view metadata are changed. Original base
files remain byte-identical. Unknown/nonmatching predictions are retained for
exact-set evaluation rather than dropped. No claims about the final corrected
metrics should be made before this evaluation finishes.

## Accounting and repeat commands

Offline evidence deduplication and code formatting add no API tokens. Do not add
the reused audit's old usage a second time. Combined totals cover the original
development attempts plus new recovery attempts; they exclude the earlier pilot,
original CLH generation and gold-informed error analysis. Time is the sum of
recorded inference sessions, excluding idle gaps and all setup/service startup.

To resume unchanged recovery settings, load the saved path and rerun the main
command; validated successful notes and model stages are reused:

```bash
RECOVERY_OUT=$(cat /scratch/yz705/clh_refinement_recovery_latest_path.txt)
.venv/bin/python -m clh_refinement_recovery.run --output-dir "$RECOVERY_OUT"
```

Report-only can be repeated without new model calls. An unchanged existing view
is reused after fingerprint checks. If inputs or recovery results have changed,
use a fresh `--view-name`, for example `combined_canonical_r2`, instead of
overwriting an earlier evaluation. An incomplete view directory also needs a
fresh name. Code or prompt changes require a new recovery output directory.

The original frozen v1 must stay unchanged until this recovery is complete.
Future experiments should apply decimal formatting in the candidate retriever
itself under a separately versioned pipeline; the current package corrects the
evaluation view without retroactively changing the recorded experiment.

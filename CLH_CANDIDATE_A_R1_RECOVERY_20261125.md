# Candidate A R1: targeted Auditor truncation recovery

This is a separate recovery script, not an edit to `clh_refinement_v2a_r1/`.
It selects records solely by execution failure, without reference labels.
It refuses failures other than confirmed Auditor-only `finish_reason=length`.
No admission IDs or particular diagnosis/code answers are hardcoded.

## Observed development run

Base: `/scratch/yz705/clh_candidate_a_r1_development_2decNHe3`.
355 notes / 183 admissions / 178 patients; 354 succeeded. Note `129029_18185`
failed in the Auditor at output budgets 4,096, 8,192, 16,384 and 30,000.
Reasoning tokens were zero. This establishes truncation; the terminal metadata
does not establish whether the raw output was repetitive, overly detailed or
otherwise pathological. The script writes structural diagnostics without source
text. It does not infer a clinical error from this execution failure.

Original R1 prompt requested short explanations, but its JSON schema did not
enforce several of those lengths and left some evidence lists unbounded.
Recovery enforces coverage reason <=300, issue reason <=450, summary <=700,
clinical concept <=200, coding uncertainty <=160 characters, and up to six
source passage IDs per coverage/issue. Existing attribute limits are retained.
All original predicted codes still get coverage; up to 12 issues as before.
The evidence limit bounds the references serialized for a finding, not the
clinical text reviewed or the number of final predicted codes.

Full note, source catalogue, existing clinical/evidence validation, uncertainty
routing, official FY2022 retrieval, Controller and one-shot Verifier remain R1.
The Auditor receives the original prompt plus a concise serialization instruction.
It starts at 16,384 output tokens and may increase to 30,000 on truncation, with
at most two recovery audit attempts. Actual output is capped by the server
context minus the full prompt and a 64-token margin. Thinking remains disabled,
temperature=0, top_p=1, seed=1. No incomplete JSON repair, note truncation,
invented quote, removal of gold labels, or forced success is performed.

This is a changed recovery policy, so combined results must be reported as
**R1 plus bounded-audit recovery**, not as if all notes had used this policy.
The 354 successful original decisions remain byte-identical. A future frozen
validation method must specify the same failure-triggered policy in advance;
do not apply it based on validation gold performance.

## Upload from Mac

```bash
scp /Users/yuhelin/Documents/ChatGPT/Capstone/clh_candidate_a_r1_recovery_20261125.tar.gz \
    /Users/yuhelin/Documents/ChatGPT/Capstone/clh_candidate_a_r1_recovery_20261125.tar.gz.sha256 \
    yz705@dope-gpu2.partners.org:/scratch/yz705/projects/CLH_reproduction/
```

## Existing idle server tmux shell

No new tmux window or model server is started. Use the existing Qwen endpoint
at `127.0.0.1:6546`; preflight verifies model ID/root/context and tokenizes
the complete Auditor input. It generates no answers.

```bash
cd /scratch/yz705/projects/CLH_reproduction
sha256sum -c clh_candidate_a_r1_recovery_20261125.tar.gz.sha256 &&
test ! -e clh_candidate_a_r1_recovery.py &&
tar -xzf clh_candidate_a_r1_recovery_20261125.tar.gz

.venv/bin/python -m pytest -q diagnostics_tests/test_candidate_a_r1_recovery.py

R1_BASE=/scratch/yz705/clh_candidate_a_r1_development_2decNHe3
R1_REC=$(mktemp -d /scratch/yz705/clh_candidate_a_r1_recovery_XXXXXXXX)
printf '%s\n' "$R1_REC" > /scratch/yz705/clh_candidate_a_r1_recovery_latest_path.txt

.venv/bin/python clh_candidate_a_r1_recovery.py prepare \
  --base-dir "$R1_BASE" --output-dir "$R1_REC" &&
.venv/bin/python clh_candidate_a_r1_recovery.py preflight \
  --base-dir "$R1_BASE" --output-dir "$R1_REC" &&
.venv/bin/python clh_candidate_a_r1_recovery.py run \
  --base-dir "$R1_BASE" --output-dir "$R1_REC" &&
.venv/bin/python clh_candidate_a_r1_recovery.py report \
  --base-dir "$R1_BASE" --output-dir "$R1_REC" \
  --v1-view-dir /scratch/yz705/clh_refinement_recovery_uFeQytnp/combined_canonical \
  --clh-project-root /scratch/yz705/projects/CLH_reproduction
```

Expected preparation: one failed-note ID, 354 preserved successes. If anything
else appears, inspect it before generation. If recovery fails, the command chain
stops; do not repeatedly create recovery folders or edit saved fingerprints.
An unsuccessful recorded recovery cannot silently receive another attempt budget.
Interrupted transport is treated as ambiguous, not automatically duplicated.
Successful checkpoints can be resumed with the same unchanged `run` command.

## Outputs, evaluation and costs

- Base directory remains read-only under a shared lock, with source fingerprints.
- Recovery: `config.json`, `base_audit_diagnostics.json`, `runtime_cases.json`,
  three prompt snapshots, `records/`, `attempts/`, `stages/`, `sessions/`.
- `summary.json`: original plus recovery tokens and inference-session seconds,
  with each component separate. All recorded failed attempts are included.
  Missing usage is not counted as zero. Baseline/gold-analysis/pilot costs excluded.
- `evaluation/evaluation.json`, `metrics.csv`: note and admission-level exact-set
  metrics, four original-CLH monitor metrics when requested, paired changes
  versus baseline and frozen V1. The same FY2022 formatting applies to every
  prediction/reference; unknown strings are retained. Macro excludes TN-only labels.
- `evaluation/canonical_evaluation_inputs_private.json`: private row-level data.
- The report overlays only successful recovery records on unsuccessful base rows;
  failed/missing recovery retains baseline. No cases disappear from evaluation.
- Source-record paths/hashes identify exactly which original/recovery result was
  used. No combined view is fabricated as a homogeneous runtime checkpoint.
- Gold is read only by `report`, never by model input preparation or generation.

If successful, combined completed=355, incomplete=0, accounting_complete=true.
Execution/validator success does not imply clinical correctness or improved F1.
The report output is immutable; another report needs a fresh `--evaluation-dir`.

## Model-selection interpretation

The original R1 development snapshot (one fallback included) gave admission
micro-F1 0.4828, macro-F1 0.2229, precision 0.4746, recall 0.4912.
Frozen V1 gave 0.4903, 0.2277, 0.4572, 0.5285. R1 improved precision but lost
recall/F1 and used 17,956,353 tokens / 112,102.49 seconds before recovery.
This does not mechanically prohibit validation. Freeze a small number of
purposeful candidates and evaluate a predefined trade-off, retaining V1 as
the current stronger F1 candidate. Do not select architecture on test outcomes.
No model weights are trained during these inference runs; prompt/rule selection
can still overfit development/validation. Report the final frozen test once
for selection purposes; do not tune the same final method based on its test errors.

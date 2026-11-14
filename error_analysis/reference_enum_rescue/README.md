# Finite source-reference rescue for admission 164964

The evaluated-note full run produced 182 valid admissions. Admission 164964 failed
with `evidence_reference: Unknown source-passage reference` on three original and
three repeated attempts. Responses stopped normally, used about 2,300 output
tokens against an 8,192 budget, and reported zero reasoning tokens. Raising the
output budget does not address the observed failure.

The original schema constrained evidence IDs only by the regex
`^N[0-9]+P[0-9]+$`, permitting IDs that look correct but do not exist in that
admission's source catalogue. This rescue changes evidence_refs.items to an
enumeration of the actual nonempty source-passage IDs for this admission. It
retains the same notes, source boundaries, clinical prompt, model, temperature,
seed, token-budget policy and exact-source Python validation. Unknown IDs are
never reassigned, removed or repaired after generation. Semantic evidence support
and clinical judgments still require review; syntax validity is not clinical truth.

## Preservation and validation

The helper imports the existing frozen `error_analysis_evaluated_v1` package.
Before inference it reconstructs all parent inputs and configuration, checks their
exact fingerprint against the saved config, and replays all saved parent records.
It proceeds only if 164964 is the sole missing admission. The parent remains
read-only under a shared lock. The helper temporarily uses the finite-ID schema
inside its own Python process and restores the original function afterward; no
original code file is edited. Its own version/hash, finite ID list and generation
schema are saved in the new folder. This avoids changing the frozen code hashes
that protect the original 182 results.

## Mac upload

Run this from a Mac-local shell, not the SSH shell:

```bash
scp /Users/yuhelin/Documents/ChatGPT/Capstone/clh_error_analysis_reference_enum_v1.tar.gz \
  yz705@dope-gpu2.partners.org:/scratch/yz705/projects/CLH_reproduction/
```

## Server: idle tmux window 0

```bash
cd /scratch/yz705/projects/CLH_reproduction
umask 077
tar -xzf clh_error_analysis_reference_enum_v1.tar.gz

EA_RUN=/scratch/yz705/clh_error_analysis_dev_evaluated_full_20261113_055648
ENUM_RUN="/scratch/yz705/clh_error_analysis_ref_enum_164964_$(date +%Y%m%d_%H%M%S)"
printf 'Rescue folder: %s\n' "$ENUM_RUN"

.venv/bin/python error_analysis_reference_enum_v1/rescue_reference.py \
  --parent-run "$EA_RUN" --output-dir "$ENUM_RUN" --preflight-only &&
.venv/bin/python error_analysis_reference_enum_v1/rescue_reference.py \
  --output-dir "$ENUM_RUN"
```

The same verified model endpoint at port 6546 is reused. No service is started or
stopped. A preflight error prevents inference. No other admission is generated.
Preflight performs no generation and saves a diagnostic of the original invalid
references without clinical quotations in console logs. Detailed source spans
and original wire responses remain in secured files.

After inference returns:

```bash
.venv/bin/python error_analysis_reference_enum_v1/rescue_reference.py \
  --output-dir "$ENUM_RUN" --report-only
python -m json.tool "$ENUM_RUN/combined_summary.json"
```

Targets: 182 preserved parent records, one new valid record, 183 total validated,
zero missing admissions and `invalid_rescue_records: {}`. Completion remains
unconfirmed until the live request and replay pass.

## Results

- `combined_results.jsonl`: original 182 + validated rescue, with origin labels.
- `combined_summary.json`: original/rescue/combined token and session-time totals,
  missing IDs, validation status and potential-issue statistics.
- `validation_report.json`: merged validation status.
- `rescue_config.json`, `generation_schema.json`, `system_prompt.txt`: frozen
  parent provenance, allowed IDs, adapter version and exact decoding schema.
- `parent_failure_diagnostics.json`: unknown IDs in each parent attempt, without
  copying clinical note or quotation text to console output.
- `attempts/`, `records/`, `catalogues/`, `sessions/`: new raw responses, usage,
  validated result, source mappings, actual context/budgets and runtime.

The original summary stays at 182: this is expected because it is not overwritten.
Use the new combined result for the final 183-admission artifact. Original costs
(currently 2,044,024 tokens, including previous failed attempts) are counted once,
then new rescue usage is added. Do not add the earlier broader-scope experiment.
The reference decoder change is labelled separately in the final provenance.

Use `--output-dir "$ENUM_RUN" --retry-failed` only after investigating any new
failure. Valid rescue results are skipped on resume. A read timeout is not blindly
retried. Changed parent data, prompts, code, or an unexpected missing case aborts
instead of silently changing the experiment.

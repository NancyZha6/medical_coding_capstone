# v2.1: compact reference presentation

The v2 full-development preflight stopped before model inference because three
admissions exceeded the existing server's 65,536-token context budget. These
were input-size failures, not thinking/output-length failures. Increasing
`max_tokens` would not fix an oversized input.

The reference formatter unnecessarily repeated hundreds of long XML locations,
metadata keys and automatic-check provenance fields in model messages. The
affected admissions also have multiple evaluated notes. The pilot did not expose
the full-cohort maximum input size.

## What changed

- Keep every clinical note, passage label, prediction, gold code and pending
  difference. No note truncation, excluded admissions or dropped difference IDs.
- Keep every selected official rule ID, kind, owner and full text, code
  description, lookup status and shown Index path. No reference passage is cut.
- Present rules and code checks as rows with named columns once, instead of
  repeating field names. Cite the same rule IDs in outputs.
- Keep full XML locations, source URLs, hashes and automatic-check provenance
  in the local audit data; do not repeat them in each model input.
- Use compact JSON separators without altering the string values.
- Record input characters, source-note characters, actual tokenizer counts and
  minimum required context in `preflight_plan.json`.

FY2022 resources, model settings, E01-E07 definitions, temperature, output budgets,
scope, deterministic checks and validation rules are unchanged. E07 remains
invalid-code checking; ordering is outside the task.

Method ID: `gold_informed_known_difference_classification_v2_1_icd2022`.
Use a fresh output directory. Existing pilot results and usage remain separate;
do not edit old `config.json` files to bypass the fingerprint check.

## Start safely from an existing v2 run

After installing the v2.1 package, run from the server project root:

```bash
.venv/bin/python -u -m gold_error_analysis.start_full \
  --previous-run /scratch/yz705/clh_gold_error_development_v2_icd2022_kYEV35BS \
  --run
```

The launcher reads the old settings, preserves the input paths and custom
generation settings, forces the entire development cohort, initializes a new
directory, and performs preflight. It starts model inference **only if preflight
succeeds**. It never copies old predictions, analyses or usage into the new run.
Omit `--run` to prepare and check without inference.

Recover the new output path after reconnecting:

```bash
FULL=$(cat /scratch/yz705/clh_gold_error_development_v2_1_icd2022_latest.txt)
.venv/bin/python -m gold_error_analysis.run --output-dir "$FULL" --report-only
```

No vLLM restart or additional GPU is required to apply this code update.
Character reductions are not exact token counts: the actual server tokenizer
must confirm that the new requests fit. If preflight still reports an oversized
request, inference remains stopped and the saved plan provides exact lengths;
do not bypass it or treat missing admissions as zero-error results.

# Final evaluated-note Qwen error-analysis experiment

## Scope and inputs

The completed independent error-analysis experiment uses the saved final Assign
predictions from CLH with Qwen3.8-27B thinking disabled. CLH itself is not rerun.
The existing patient-level development partition contains 178 patients, 183
admissions and 355 evaluated ICD-10-CM notes. Reference labels and gold evidence
are excluded from the Error Analyzer's inference input.

Only baseline-evaluated note IDs in the frozen identifier manifest are included.
The complete source text of each selected note is retained. Codes are unioned
and deduplicated by admission. The 33 additional source notes present in 25
development admissions are excluded from this experiment's review context.
The prior broader-scope 388-note run is a separate historical experiment.

Server input paths:

```text
Predictions:
/PHShome/yz705/research/codeseeker/experiments/agentic-system/mdace-qwen-structured-qwen_structured_full_YT4o2aC3/e3b8eddc158d36b5b5619e764aa60ecc/assign_responses.json

Notes:
/scratch/yz705/projects/CLH_reproduction/data/mdace/processed/mdace_notes.parquet

Manifest:
/scratch/yz705/mdace_identifier_manifest_20261109_200102/identifier_manifest_patient60_20_20_seed1.csv
```

These research inputs are external to this code-only commit. They must be
available in the authorized research environment to reproduce the run.

## Code and prompt versions

- `tools/run_evaluated_development.py`: fresh evaluated-only full development run.
- `tools/retry_failed_development.py`: shared tested source-passage engine; the
  full runner imports this implementation without inheriting any old results.
- `reference_enum_rescue/rescue_reference.py`: finite-ID schema rescue for the
  one admission unresolved after the main run and a repeated retry.
- `scripts/common.py`: input allowlists, alignment checks, case construction and
  strict Python validation.
- `scripts/validate_outputs.py`: shared source validation utilities imported by
  the engine. For final jobs, use their own `--report-only` entry points.
- `prompts/error_analysis_system.txt`: original taxonomy and synthetic examples;
  the engine replaces its output-format section with the source-reference
  format. The exact resulting system prompt is saved in each output directory.
- `tools/start_retry_server.sh`: optional guarded larger-context model launcher;
  it checks native context support and free GPU/port, and stops no existing process.

An uploaded frozen package used folder `error_analysis_evaluated_v1/`. The source
files in this repository live under `error_analysis/`. Either layout works for a
new run. Use the matching `--code-dir` when rescuing a run. Keep the package/code
snapshot for an existing run: changing hashed code or inputs prevents resume.

## Serving and generation

Model checkpoint: `/netapp3/raw_data3/share/llm_public_host/Qwen3.8-27B`.
Served name: `qwen38-27b`; endpoint: `http://127.0.0.1:6546/v1`.
Observed serving version: vLLM 0.31.0. The recorded experiment used GPU 6 in
`clh_benchmark:error_analysis_gpu6` and a 65,536-token serving context.

Generation: temperature 0, top_p 1, seed 1, thinking disabled, concurrency 1.
Initial output budget is 8,192, capped by actual remaining context minus 64.
Only a length-limited response raises the requested budget, up to 30,000 and
available context. The model returns source-passage IDs; Python resolves exact
note IDs, character spans and quotations. Every result receives source/schema
validation. Raw attempts, failures, actual usage and session times are retained.

The last unresolved admission generated syntactically plausible but nonexistent
source IDs. The separate rescue replaced the reference-format regex with an
enumeration of that admission's actual source IDs during constrained generation.
It preserved source text, clinical prompt, model settings and strict validation.
Its decoder change and record origin are explicitly recorded; 182 main results
were retained and one result was regenerated. This does not establish clinical
correctness of the model's potential-error judgments.

## Reproduce directly from the checkout

Use the project's existing research environment with pydantic, httpx and polars.
From the repository root on the server, with a verified ready model server:

```bash
umask 077
EA_RUN="/scratch/yz705/clh_error_analysis_dev_evaluated_full_$(date +%Y%m%d_%H%M%S)"
.venv/bin/python error_analysis/tools/run_evaluated_development.py \
  --predictions /PHShome/yz705/research/codeseeker/experiments/agentic-system/mdace-qwen-structured-qwen_structured_full_YT4o2aC3/e3b8eddc158d36b5b5619e764aa60ecc/assign_responses.json \
  --notes /scratch/yz705/projects/CLH_reproduction/data/mdace/processed/mdace_notes.parquet \
  --manifest /scratch/yz705/mdace_identifier_manifest_20261109_200102/identifier_manifest_patient60_20_20_seed1.csv \
  --output-dir "$EA_RUN" --preflight-only &&
.venv/bin/python error_analysis/tools/run_evaluated_development.py \
  --output-dir "$EA_RUN"

.venv/bin/python error_analysis/tools/run_evaluated_development.py \
  --output-dir "$EA_RUN" --report-only
```

The cohort guard requires 183 admissions / 355 notes. A new output directory
starts with zero inherited results and zero old usage. Resume the same folder;
valid records are replayed and skipped. Inspect the saved cause before adding
`--retry-failed` for a missing case. No blind repeat occurs after read timeouts.

For the recorded one-case failure, when it is the only missing admission:

```bash
ENUM_RUN="/scratch/yz705/clh_error_analysis_ref_enum_164964_$(date +%Y%m%d_%H%M%S)"
.venv/bin/python error_analysis/reference_enum_rescue/rescue_reference.py \
  --parent-run "$EA_RUN" --code-dir "$PWD/error_analysis" \
  --output-dir "$ENUM_RUN" --preflight-only &&
.venv/bin/python error_analysis/reference_enum_rescue/rescue_reference.py \
  --output-dir "$ENUM_RUN"

.venv/bin/python error_analysis/reference_enum_rescue/rescue_reference.py \
  --output-dir "$ENUM_RUN" --report-only
```

If the main run already completes all cases, use its own results; do not force
a rescue or rerun a valid case. New inference is not guaranteed to produce
identical model findings, so use the saved raw responses and frozen inputs to
audit the recorded experiment.

## Recorded final artifacts

Main run:
`/scratch/yz705/clh_error_analysis_dev_evaluated_full_20261113_055648`

Final rescue/combined run:
`/scratch/yz705/clh_error_analysis_ref_enum_164964_20261114_222709`

The final directory contains `combined_results.jsonl`, `combined_summary.json`,
`validation_report.json`, original-failure diagnostics, the exact generation
schema, raw rescue response, source catalogue, model card, usage and session time.
The original 182-result directory remains unmodified. Raw clinical notes,
individual analyses, source catalogues and patient/note identifier tables are kept
on the research server, not included in this code-only folder.

Final console/report verification:

| Quantity | Recorded value |
|---|---:|
| Valid admissions | 183 / 183 |
| Missing or invalid admissions | 0 |
| Admissions with potential issues | 180 |
| Admissions with no issue detected | 3 |
| Total potential issues | 757 |
| E01 missing diagnosis findings | 385 |
| E02 unsupported code findings | 294 |
| E03 wrong clinical concept findings | 9 |
| E04 assertion/temporal findings | 4 |
| E05 wrong specificity/modifier findings | 65 |
| Input tokens, including failed attempts | 1,844,648 |
| Output tokens, including failed attempts | 210,627 |
| Total tokens | 2,055,275 |
| Sum of inference-run wall time | 9,352.339802 seconds (2:35:52.34) |
| Sent attempts with unreported usage | 0 |

The main run including its repeated failed attempts cost 2,044,024 tokens. The
finite-ID rescue added 11,251 tokens. The final total counts each once and
excludes the older broader-scope experiment. Run wall time excludes idle gaps,
separate preflight-only sessions and offline postprocessing.

These are potential issue counts, not verified clinical errors or coding F1.
One admission can have several findings, and one finding may involve several
codes. Admission counts by error type can overlap.

## Tests

```bash
python -m pytest -q error_analysis/tests
```

The final-only tests cover evaluated-note scope, gold-field exclusion, source
alignment, exact evidence validation, adaptive budgets, frozen metadata, finite
reference IDs, checkpoints, merge provenance and usage accounting without patient
data or GPU inference. The runtime files remain byte-identical to the successful
experiment; obsolete experiment entry points are excluded from this tree.

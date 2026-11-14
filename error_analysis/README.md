# Final Qwen ICD-10-CM error-analysis code

This folder contains the runtime files needed for the completed 183-admission,
355-note development experiment and the one-case finite-reference rescue.
Start with [REPRODUCE_FINAL.md](REPRODUCE_FINAL.md) for inputs, exact parameters,
commands, final artifact locations and aggregate results.

## Entry points

- `tools/run_evaluated_development.py`: fresh full development review using only
  baseline-evaluated ICD-10-CM notes and source-passage references.
- `reference_enum_rescue/rescue_reference.py`: regenerate the sole unresolved
  admission using an enumeration of actual source IDs, then combine it with the
  other 182 validated records.
- `tools/start_retry_server.sh`: the guarded 65,536-context server launcher used
  by this experiment. It does not stop existing processes.

## Required shared runtime

`tools/retry_failed_development.py` is the exact source-reference engine imported
by the final full-run entry point. Its historical filename does not make it an
obsolete experiment: its catalogue, request, retry, validation and accounting
functions were used in the successful run. Preserve this file unchanged because
it is included in frozen code hashes. Use the full-run and rescue entry points
above rather than its older standalone CLI.

`scripts/common.py` and `scripts/validate_outputs.py` are imported runtime
requirements. `prompts/error_analysis_system.txt` supplies the taxonomy and
synthetic examples; the engine builds the source-reference output instructions
from this template. Exact generated prompts are saved with each run.

The older exact-quotation runner, whitespace recovery tool, broader-scope
experiment instructions and their tests are excluded from the current tree.
Clinical notes, per-case inference outputs and identifier tables remain outside
the repository. Model-detected findings are potential issues, not confirmed
clinical errors or coding F1 scores.

## Tests

```bash
python -m pytest -q error_analysis/tests
```

Tests use synthetic inputs and mock HTTP responses, with no patient data or GPU
inference. They check evaluated-note scope, source alignment, references, budgets,
resumption, validation, parent preservation and token accounting.

# Frozen C08 held-out test

C08 was selected using matched full-output validation results. Micro-F1 and
macro-F1 remain co-primary; precision, micro-recall, macro-recall, per-code
sensitivity/support and FP per admission are reported. No Top-10 truncation.

## Runtime

Each of the 84 evaluated test notes receives a fresh V1 Auditor request. The
same enhanced FY2022 top8 retriever feeds a compact-JSON Controller. There is
no pre-run B1 Controller dependency. Unknown evidence IDs are rejected; exact
repeated audit evidence IDs may be deduplicated under the unchanged validator.

Model: qwen38-27b; local checkpoint Qwen3.8-27B; thinking=false, temperature=0,
top_p=1, seed=1; context>=65536; one note at a time and one correction round.
Initial output=4096, maximum=16384, maximum three attempts per stage. Output
increases only on length truncation and is capped by context minus prompt and
64 safety tokens. Full note text is retained.

After a valid audit and nonfatal C08 Controller exhaustion, the frozen B1
Controller can run on demand as a technical fallback; the record remains
failed for C08 and all its costs are included. Failed audit/fallback retains
original CLH predictions. Ambiguous network/server requests stop. Resuming
never resets saved failed-stage budgets. Gold is read only by evaluation.

## Launch

From the server project root, after source verification and API readiness:

```bash
bash run_clh_c08_test_20261130.sh
```

The launcher refuses an existing test pointer, prepares the fixed test cohort,
preflights all Auditor requests without generation, and launches one detached
worker in `clh_benchmark`. It runs evaluation automatically after full success.
Use the saved pointer for status or explicit evaluation:

```bash
OUT=$(cat /scratch/yz705/clh_c08_test_latest_path.txt)
.venv/bin/python run_clh_c08_test_20261130.py status --output-dir "$OUT"
```

## Evaluation and costs

There are 84 notes, 60 admissions and 59 patients. All admissions of a patient
remain in one split. Compare original CLH and frozen C08 using the same note
scope, canonical FY2022 formatting, complete unordered code sets and admission
union. A patient-cluster bootstrap keeps both admissions from the same patient
together. Per-code sensitivity is undefined when positive support is zero.

All fresh Auditor, Controller, fallback and failed requests are counted.
Original CLH was previously run; its historical inference cost is excluded and
not imputed. Worker time is measured for this fresh refinement only, not the
whole historical CLH experiment. Test outcomes must not select new prompts,
retrieval depth, failure policies, or another variant in this experiment.

Source files and synthetic checks are committed. Private runtime cases, notes,
identifiers, gold labels, predictions and usage ledgers stay outside GitHub.

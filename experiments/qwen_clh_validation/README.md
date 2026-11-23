# Qwen CLH validation experiment

Run the frozen, gold-blind Evidence Auditor and Adaptive Controller on the
existing patient-level validation split: 121 evaluated ICD-10-CM notes,
59 admissions and 59 patients. Each model input remains one evaluated note;
admission-level evaluation takes the union of codes across those notes.

The entry point is `run_clh_validation_20261119.py` at the repository root.
It reuses `clh_refinement` and `clh_refinement_recovery` without changing their
prompts, source fingerprints, or the completed development experiment.
`gold_error_analysis` supplies shared data utilities and the pinned FY2022
April 1 reference bank; its previous case analyses are not model inputs.

## Run

Use an existing idle tmux shell in the server project. The launcher does not
start a model server or allocate GPUs. Defaults expect the same local Qwen
service at `http://127.0.0.1:6546/v1`, model `qwen38-27b`, with at least
65,536 tokens of context. Thinking is disabled; temperature=0, top_p=1, seed=1.

```bash
cd /scratch/yz705/projects/CLH_reproduction
sha256sum -c run_clh_validation_20261119.py.sha256

VAL_OUT=$(mktemp -d /scratch/yz705/clh_refinement_validation_v1_XXXXXXXX)
printf '%s\n' "$VAL_OUT" > /scratch/yz705/clh_refinement_validation_latest_path.txt

.venv/bin/python run_clh_validation_20261119.py prepare \
  --project-root "$PWD" --output-dir "$VAL_OUT"

curl -fsS --max-time 10 http://127.0.0.1:6546/v1/models &&
.venv/bin/python run_clh_validation_20261119.py run \
  --project-root "$PWD" --output-dir "$VAL_OUT"
```

The default private input paths are defined by `clh_refinement/run.sh`.
Set `PREDICTIONS`, `NOTES`, and `MANIFEST` to override their locations before
the first preparation. Baseline predictions and manifest identities must
still match the frozen fingerprints. Inputs are not included in Git.

The script validates source, baseline and split fingerprints before inference.
It saves an immutable `validation_protocol.json`, checks the complete validation
cohort, runs preflight, and completes a base pass. Status-selected failures may
use the same bounded technical recovery as development: duplicate-only evidence
ID repair, or a larger, context-capped Auditor output budget. Gold disagreement
and scores never select recovery cases. Partial runs, ambiguous requests, and
missing usage stop final-success reporting.

Base output budgets remain 4,096 initial / 16,384 maximum with up to three
attempts per stage. Recovery can use a 30,000-token Auditor budget capped by
context minus full input minus 64; Controller settings remain unchanged.

## Results and resume

```bash
VAL_OUT=$(cat /scratch/yz705/clh_refinement_validation_latest_path.txt)
.venv/bin/python -m json.tool "$VAL_OUT/validation_summary.json"

# Resume unchanged settings; successful records and stages are reused.
.venv/bin/python run_clh_validation_20261119.py run \
  --project-root "$PWD" --output-dir "$VAL_OUT"
```

Only resume after resolving any unconfirmed server-side requests. Do not edit
the frozen packages or prompts inside an existing experiment.

Outputs include `base/`, optional `recovery/`, the canonical evaluation view,
and `validation_summary.json`. The summary points to the exact evaluation
file. Primary metrics are admission-level micro-F1, active-label macro-F1,
micro-precision and micro-recall, with note-level metrics also saved.
Baseline, validity-only and refined predictions use the same FY2022
format-only normalization. The original CLH monitor is checked separately.

Tokens include recorded failed attempts and recovery, without double-counting
reused responses. Time is the sum of recorded refinement inference sessions;
it excludes original CLH inference, development, gold error analysis, service
startup and idle intervals. A completed execution is not a claim that every
predicted code is correct.

Retain the fixed patient split. Earlier baseline inference and technical pilots
included some current test patients; preserve this disclosure in final reporting.
Use development and validation for further choices, then freeze the entire
pipeline before evaluating the final test cohort.

## Verification

```bash
.venv/bin/python -m pytest -q \
  clh_refinement/tests clh_refinement_recovery/tests \
  experiments/qwen_clh_validation/test_launcher.py
```

The tests use synthetic data and mock APIs, without real patient inference.
Keep private inputs, runtime cases, attempts, caches, and per-patient predictions
outside this source directory and outside Git.

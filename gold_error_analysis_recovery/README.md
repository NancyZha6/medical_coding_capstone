# Targeted recovery for frozen gold_error_analysis v2.1

This separate package recovers incomplete admissions without editing the original
`gold_error_analysis/` package, frozen configuration, original attempts or the
already validated records. It imports that exact base package and refuses to run
if its code, prompts, inputs or settings no longer match the base fingerprint.

It is intended for the observed validation failures: omitted/repeated difference
IDs and `is_replacement=true` on a group containing only FP or only FN. These
responses ended with `finish_reason=stop`; increasing output budgets is not the
remedy for those recorded failures.

## What recovery does

1. Replay all saved successful base records through the original validator.
   Only admissions missing a valid record are targets.
2. Try saved attempts for each target, newest first. The only permitted offline
   edit is changing `is_replacement=true` to `false` on a group whose explicitly
   named, known members are all FP or all FN. This describes the structure of
   that group; it adds no clinical assertion. Categories, reason text, evidence,
   code IDs and group membership are unchanged. The original raw response and
   the exact patch are retained as provenance.
3. Accept an offline result only if the **entire original validator** passes,
   including complete unique difference coverage, taxonomy, evidence and rules.
   Unknown/repeated IDs and omitted differences are not deleted, invented or
   assigned a fallback label to force success. If the saved responses remain
   invalid, the admission still needs model recovery.
4. Send only the remaining admissions to the same server/model, using the same
   evaluated notes, full P/G context, FY2022 resources and generation settings.
   A new structured transport requires every pending difference ID as an object
   key in `assignments`; group definitions provide its explanation/category.
5. A mixed FP+FN group explicitly asserts a supported replacement. Python derives
   the structural flag from these model-assigned members. A one-sided group
   cannot receive a true flag. All results are converted to the original wire
   format and pass the unchanged original full validator before acceptance.

The recovery transport is a documented inference strategy change, not a claim
that the initial run succeeded unchanged. Grouping decisions for online recovery
are newly generated; offline repaired groups remain exactly as originally named.
Both are distinguished in result provenance. No independent clinical verification
is claimed; the original taxonomy and uncertainty categories remain in force.

## Install

In a **local Mac terminal**:

```bash
scp /Users/yuhelin/Documents/ChatGPT/Capstone/clh_gold_error_recovery_v1.tar.gz \
  yz705@dope-gpu2.partners.org:/scratch/yz705/projects/CLH_reproduction/
```

In the **existing idle server tmux window**:

```bash
cd /scratch/yz705/projects/CLH_reproduction
tar -xzf clh_gold_error_recovery_v1.tar.gz
```

The archive installs only `gold_error_analysis_recovery/`; it does not replace the
frozen base package or require new dependencies. Do not update its code while a
recovery is active. Inference requires the existing vLLM server; offline repair
and reporting require no server connection.

## First try zero-token offline recovery

```bash
BASE_RUN=/scratch/yz705/clh_gold_error_development_v2_1_icd2022_h58n02wx
RECOVERY=$(mktemp -d /scratch/yz705/clh_gold_error_recovery_v1_XXXXXXXX)
printf '%s\n' "$RECOVERY" > /scratch/yz705/clh_gold_error_recovery_v1_latest.txt

.venv/bin/python -u -m gold_error_analysis_recovery.run \
  --base-run "$BASE_RUN" --output-dir "$RECOVERY" --offline-only
```

`--offline-only` returning zero means the offline operation completed, not that
every admission was necessarily recovered. Check `failed_or_incomplete` and the
listed IDs. Offline recovery may resolve one, several or none of the failed
admissions; that depends on what the actual saved responses contain.

## Complete only the remaining admissions

```bash
.venv/bin/python -u -m gold_error_analysis_recovery.run \
  --output-dir "$RECOVERY"
```

This automatically checks the model and context before inference. It makes no
API request if all targets are already recovered. Only the base-run incomplete
IDs can be targeted; already validated base admissions are never re-run.
The original temperature/top_p/seed are 0/1/1, thinking remains disabled, and
token budgets use the frozen settings. Output budgets increase only after an
actual length-limited response. Transport/read-timeout or thinking errors stop
the invocation instead of blindly resending possibly active requests.

Each invocation allows at most the base setting's attempt count (normally 3).
Failed recovery attempts are retained and skipped on an ordinary resume; an
explicit `--retry-failed` retries only the still incomplete targets.

Both the base-run lock and recovery lock prevent concurrent writes/inference
against the same run. The base is opened read-only; it is never edited.

## Combined results, tokens and time

```bash
.venv/bin/python -m gold_error_analysis_recovery.run \
  --output-dir "$RECOVERY" --report-only

.venv/bin/python -m json.tool "$RECOVERY/combined_summary.json"
```

Files under `$RECOVERY`:

| File | Meaning |
| --- | --- |
| `combined_results.jsonl` | Base validated records plus recovered records, with origin metadata |
| `combined_summary.json` | Completion, classes, uncertainty, costs, time and remaining IDs |
| `combined_taxonomy_counts.csv` | Issue groups, unique admissions and FP/FN items per E01-E07 category |
| `combined_admission_summary.csv` | Per-admission IDs, note membership, status and record origin |
| `combined_difference_classification.csv` | Every original FP/FN, including incomplete status if unresolved |
| `records/` | Recovered analyses, canonical wire, source attempt and exact structural repairs |
| `attempts/` | Actual new requests/responses, usage, schema hashes, budgets and retry status |
| `offline_repair_audit.json` | Why each original candidate could/could not pass offline |
| `preflight_plan.json` | Context counts for the still-pending recovery requests |
| `recovery_config.json` | Base config hash, target IDs, recovery code/prompt hashes and frozen settings |

`tokens_all_recorded_attempts` equals **all original base attempts + all new
recovery attempts**, including failures. Offline reused responses already belong
to the base ledger and are never charged again. The earlier pilot is separate.
If `sent_attempts_without_usage>0`, totals are recorded portions, not complete
known usage. No missing usage is assumed to be zero.

Base and recovery inference session times are reported separately and added in
`inference_session_wall_seconds_sum`. Offline-repair and preflight-only sessions
are separate; idle gaps between invocations are excluded. Hard-killed sessions
are flagged as unfinished, not assigned a fabricated duration.

For the current 183-admission cohort, the completion condition is:
`completed_admissions=183`, `failed_or_incomplete=0`,
`covered_difference_items=2073`, `invalid_recovery_records={}`.
UNCLASSIFIED may still appear as an honestly unresolved explanation, not an
execution failure. Missing cases are never treated as no-error controls.

## Reconnect

```bash
cd /scratch/yz705/projects/CLH_reproduction
RECOVERY=$(cat /scratch/yz705/clh_gold_error_recovery_v1_latest.txt)
.venv/bin/python -m gold_error_analysis_recovery.run --output-dir "$RECOVERY" --report-only
```

## Validated development recovery

The completed server run retained 180 valid base admissions and recovered the
three incomplete admissions, yielding **183 completed, zero incomplete**.
Two admissions passed offline structural repair (one and four replacement flags,
respectively); one admission passed a new fixed-assignment model request.
All recovered results passed the unchanged original full validator.

| Recorded usage | Prompt tokens | Completion tokens | Total tokens |
| --- | ---: | ---: | ---: |
| Base run, including failed attempts | 4,003,677 | 455,350 | 4,459,027 |
| Additional recovery inference | 32,021 | 3,159 | 35,180 |
| Combined | 4,035,698 | 458,509 | 4,494,207 |

Offline repairs consumed no additional API tokens. The earlier pilot is separate
from these totals. These are execution/validation outcomes, not independent
clinical adjudication of the model's explanations.

The final combined artifacts are on the authorized server at
`/scratch/yz705/clh_gold_error_recovery_v1_THJ2R5qg/`; the base run is at the
`BASE_RUN` path above. The code reads these locations when explicitly requested;
the run artifacts themselves are not part of this package.

## Tests

```bash
python -m pytest -q gold_error_analysis_recovery/tests
```

Synthetic data and mocked API tests verify that only the permitted flag changes,
no missing ID is invented, base files are byte-identical, full validation is
preserved, successful base cases are not requested, raw-response replay detects
tampering, and old/new usage is accumulated without double counting.

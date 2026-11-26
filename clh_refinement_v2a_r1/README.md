# CLH Candidate A R1: separate clinical support from code mapping

Independent revision, dated 2026-11-24. It does not overwrite `clh_refinement`,
`clh_refinement_recovery`, `clh_refinement_v2a`, their prompts, or previous results.
The first release permits **development only**. Validation/test are rejected
by the CLI; they will require a separately reviewed, frozen experiment release.

## R1 changes and reason

The earlier two-note A pilot completed but sent only Auditor requests. It found
9 issues, all with a global uncertain label; even requests for code retrieval
were routed directly to defer. R1 replaces that model field with two axes:
`clinical_support` (clear/uncertain/contradicted) and `coding_uncertainty`
(none/code_mapping/coding_applicability/mixed).

A direct, affirmed, temporally identified patient/family statement with clear
clinical support may go to official retrieval when only code mapping is unknown.
This also works if the Auditor tentatively selected review for that mapping
question. It is NOT permission to edit: Controller constraints, the independent
Verifier step and atomic commit remain in force. Unknown activity status,
indirect evidence, negation, clinical uncertainty and unresolved applicability
are still deferred. A clearly documented uncertain diagnosis in a Discharge
summary may reach official review, but can pass final verification only under
the existing scoped inpatient-discharge convention, not merely because the
note is a discharge summary. No patient identifiers or particular code answers determine
the routing.

Auditor free-text rationales and free-text mapping-uncertainty lists are not
forwarded to later decision stages. The original audit remains saved, while the routing view supplies structured
facts, a neutral issue description and the typed uncertainty category.
Controller/Verifier use actual retrieved official candidates. The Auditor
prompt explicitly prohibits guessing ICD code numbers before retrieval.
Extracted clinical concepts/attributes are still model outputs, not verified
facts; code membership and final source-based verification remain necessary.

`summary.method` now uses the actual experiment config. Summary also includes
clinical-support counts, mapping/applicability counts, routing reasons, and
completed-record stage coverage. This corrects a display bug in the prior A
runner, without rewriting its saved outputs or affecting the old model calls.

The old pilot and its 43,841 recorded tokens remain separate. R1 requires a
fresh output directory and new Auditor calls because the schema/prompt changed;
do not copy old stages or change old fingerprints to resume across versions.

## What changes

One evaluated note follows this path:

1. Auditor reviews existing codes and potentially missing concepts. Each issue
   has structured evidence: basis, assertion, time, experiencer, documented
   attributes, and unresolved coding questions.
2. The existing FY2022 lexical retriever returns up to 8 candidates per issue.
   Ranking/scores/identities are unchanged; known code strings get consistent
   decimal formatting. This is Candidate A, not retrieval-enhanced Candidate B.
3. Controller proposes edits. It cannot commit them.
4. One batched Verifier reviews all structurally eligible edits against the full
   original note and bounded official context. It does not receive gold,
   FP/FN, Controller free-text rationale, or confidence.
5. Software aligns source quotations, checks references and gating conditions,
   and commits accepted edits transactionally. If a replacement fails any new
   code check, the old code remains. Different accepted edits can still proceed.

Wrong source references may be relocated within the **same note** when the
quotation has a unique exact or whitespace-only match. Words/punctuation are
never rewritten. Unknown IDs, missing or ambiguous quotes are rejected. The
original raw model response, requested quote/ref, aligned text and offsets are
preserved. Relocation is not permission to change a diagnosis.

Supported defaults need supplied official conventions. An indirect-only
diagnosis, unresolved temporal status, wrong experiencer, unsupported attribute,
or incomplete semantic check cannot pass. Family history may support an actual
family-history code, not the patient's disease code. Inpatient uncertain
discharge diagnosis requires the scoped official rule and a Discharge summary;
it is not applied indiscriminately to progress/radiology notes.

Source matching is deterministic; clinical support and code applicability remain
model judgments. This is not independent clinical adjudication and cannot
guarantee improved metrics. A deferred edit is a completed, recorded decision;
a malformed/truncated/transport-failed stage is an explicit incomplete fallback.
Do not compare those two statuses as if they meant the same thing.

## Files and dependencies

- `schema.py`: structured audit and per-code/per-edit verification schemas.
- `protocol.py`: narrow ID deduplication, structural proposals, exact quote
  alignment, semantic gates and transactional commit.
- `reference.py`: V1 candidate ranking plus bounded, deduplicated verification
  context from the same pinned FY2022 bank and its Index/PDF sources.
- `pipeline.py`: audit -> retrieve -> propose -> verify -> commit.
- `client.py`: existing token/time accounting and cache verification, with a
  single verifier generation per note across resumes.
- `run.py`, `run.sh`: development preparation/preflight/run/resume.
- `evaluate.py`: separate gold-aware note/admission evaluation; optional paired
  comparison to the frozen V1 development view on matching input notes.
- `prompts/`: three new prompts; no changes to the old prompts.
- `tests/`: synthetic/mocked tests without real patient model requests.

Requires the existing **unchanged** `clh_refinement` and `gold_error_analysis`
packages, their pinned FY2022 bank, and the server's existing Pydantic 2/httpx/
parquet dependencies. Runtime input preparation whitelists note text, IDs and
baseline output; gold and earlier analyses are excluded. All source/prompt/
reference/settings/input fingerprints are frozen in each new `config.json`.

## Model, budgets and accounting

- Same `qwen38-27b` model/root on `http://127.0.0.1:6546/v1`.
- Thinking false, temperature 0, top_p 1, seed 1, one-note concurrency.
- Server context at least 65,536. Full prompts are tokenized; output is capped
  by context minus input minus 64. Clinical text is never truncated.
- Auditor starts at 4,096 output tokens; only length truncation increases its
  budget, up to 30,000, at most four attempts per invocation. This incorporates
  a bounded larger-budget step instead of needing a separate V1 recovery package.
- Controller: initial 4,096 / maximum 16,384; at most three attempts per invocation.
- Verifier: maximum 16,384 and **one generation request per note in this run**.
  Tokenization may reserve less if needed. A successful verifier stage is reused.
  A failed verifier attempt is not automatically regenerated on resume.
- No-edit/fully deferred notes skip the Verifier. Shared rules and the complete
  note are sent once per verifier request, avoiding per-issue rule duplication.

Usage counts all sent attempts, including failures, separately by stage.
Missing usage is flagged rather than treated as zero and prevents a successful
inference exit, even if all returned clinical records were structurally valid.
Session time excludes model startup and idle gaps. API completion tokens already
include any reasoning token detail, which must not be added twice. This new run's
cost excludes old CLH, V1 refinement and gold-error-analysis runs.

## Upload and two-note pilot

From the Mac, upload the new archive and its checksum supplied with this release.
In an existing idle server tmux shell:

```bash
cd /scratch/yz705/projects/CLH_reproduction
sha256sum -c clh_refinement_v2a_r1_20261124.tar.gz.sha256
test ! -e clh_refinement_v2a_r1 && tar -xzf clh_refinement_v2a_r1_20261124.tar.gz
.venv/bin/python -m pytest -q clh_refinement_v2a_r1/tests

A_OUT=$(mktemp -d /scratch/yz705/clh_candidate_a_r1_pilot_XXXXXXXX)
printf '%s\n' "$A_OUT" > /scratch/yz705/clh_candidate_a_r1_pilot_latest_path.txt
bash clh_refinement_v2a_r1/run.sh offline "$A_OUT"

curl -fsS --max-time 10 http://127.0.0.1:6546/v1/models &&
bash clh_refinement_v2a_r1/run.sh preflight "$A_OUT" &&
bash clh_refinement_v2a_r1/run.sh run "$A_OUT"

bash clh_refinement_v2a_r1/run.sh evaluate "$A_OUT"
.venv/bin/python -m json.tool "$A_OUT/summary.json"
```

Pilot selects the first two development notes in the existing manifest order,
not validation failure cases. It checks execution, not clinical improvement.
Preflight initially checks Auditor; dynamic Controller/Verifier requests are
tokenized immediately before sending. The wrapper does not start/stop services,
create tmux windows or allocate GPUs. If the service is unavailable, inspect the
existing server rather than launching duplicates.

Do not launch the full development experiment until pilot records are complete,
usage is accounted for and evidence/transaction traces have been reviewed.

## Full development and comparison

After pilot review, use a **fresh** directory:

```bash
A_FULL=$(mktemp -d /scratch/yz705/clh_candidate_a_r1_development_XXXXXXXX)
printf '%s\n' "$A_FULL" > /scratch/yz705/clh_candidate_a_r1_development_latest_path.txt
bash clh_refinement_v2a_r1/run.sh offline "$A_FULL" --all-notes
bash clh_refinement_v2a_r1/run.sh preflight "$A_FULL" &&
bash clh_refinement_v2a_r1/run.sh run "$A_FULL"

bash clh_refinement_v2a_r1/run.sh evaluate "$A_FULL" \
  --v1-view-dir /scratch/yz705/clh_refinement_recovery_uFeQytnp/combined_canonical
```

The full cohort is 355 notes / 183 admissions / 178 patients. No other split is
sent to agents. Evaluation reports baseline, validity, A, and (when supplied)
V1-refined results on the same selected inputs. Known FY2022 code identities are
normalized equally in every prediction and reference set; unknown strings are
retained. The original CLH monitor is called separately. Primary metrics remain
micro-F1, macro-F1, micro-precision and micro-recall; note/admission results,
paired changes and cost are saved. Pilot admission unions may be partial and
are explicitly marked, not reported as complete-cohort performance.

## Outputs and failure handling

`config.json`, `runtime_cases.json`, three saved prompt snapshots, `records/`,
`stages/`, `attempts/`, `sessions/`, `predictions.json` and `summary.json` are new.
Each accepted/rejected edit preserves structural checks, verifier result,
aligned evidence and reasons. `evaluation/` is separately gold-aware.

For an unchanged run, `bash clh_refinement_v2a_r1/run.sh run "$A_OUT"` resumes missing
notes and reuses successes; `retry` retries explicit failed records. Neither
command can bypass an exhausted one-shot verifier or ambiguous transport request.
Inspect those first. An altered prompt/budget/source needs a new experiment;
do not edit saved hashes, copy old stages into a new configuration or force
an unresolved request to be counted as zero. An earlier successful audit and
Controller remain saved even if the verifier fails; unverified edits are never
committed. Failed notes fall back to the original baseline and remain incomplete.

Runtime data and per-patient outputs belong in authorized private storage, not
Git. Keep only code, prompts, tests and release metadata in the new source folder.

This release has local tests/offline checks only. Real server pilot, performance
gain, cost tradeoffs and later validation selection still require measurement.

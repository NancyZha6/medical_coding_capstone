V3 fixes: ignore hidden AppleDouble metadata in prompt/source discovery;
continue to the next candidate depth when token preflight raises context_overflow.
C24 is an adaptive up-to24 arm, NOT fixed top24. Depth selection 24/20/16/12/8
uses only token capacity, with 4096 initial output + 256 extra + 64 safety tokens.
Complete note and rules for every selected candidate are retained. No semantic
rule interning/table-packing is adopted: the tokenizer probe did not help.
All 49 pilot records per arm remain reused. C24 pilot requests fit top24 already.
Full preflight still must pass for all remaining 306 notes before launch.
No service restart required. Use existing ports 6546,6548,6547.
Archive is USTAR with no AppleDouble or extended metadata headers.

Full development release 2026-11-28 v2

New package; previous v1/v2, pilot and recovery directories remain unchanged.
Scope: development only, 355 evaluated notes, 183 admissions, 178 patients.
Three independent API workers: C08 6546 (GPU6), C24 6548 (GPU7), COV8 6547 (GPU5).
Hardware assignment/startup is an external operation, never performed here.
The third server must clone C08 serving flags. Different GPUs and reused pilot
hardware are disclosed: C24 pilot used GPU6/6546, remaining C24 uses GPU7/6548.
Timing is descriptive, not a paired hardware benchmark.

  bash run_clh_c_full_20261128_v3.sh

This prepares a fresh directory, verifies the original v2 pilot and recovery,
reuses 49 records per arm (47 original and 2 recovered for COV8), preflights the
306 remaining requests per arm, then starts three tmux worker windows.
No inference starts until all three static preflights pass. C24 chooses the
largest candidate depth in 24/20/16/12/8 that fits the complete serialized
prompt plus the fixed 4096-token output, 64-token safety, and 256-token margin.
The selected depth is recorded per note. C08 remains fixed at top8. If C24
cannot fit even at top8, the note remains an explicit failure; no clinical
note, audit issue, or official rule is dropped. Dependent COV8 requests are
budget-checked immediately before generation.

Prompts, model, FY2022 references and sampling settings remain unchanged.
C08/C24 have identical lossless compact input encoding. C08 is fixed top8;
C24 requests top24 and uses the deterministic token-budget fallback above.
That fallback changes retrieval breadth only for notes that would otherwise
exceed the complete prompt budget. COV8 preserves B1 codes and adds/defer only.
Every new COV8 note has the same bounded recovery policy:
- Only duplicate-discovery exhaustion or truncated addition activates recovery.
- Salvage the latest complete eligible duplicate-discovery response, validate
  each item, reindex IDs, remove only objects identical in every other field.
  Same labels with differing evidence/state/reason remain separate.
- Replay successful discovery/triage/addition stages from raw validated caches.
- Missing addition batches become singleton requests, reason<=400 characters,
  4096 initial/8192 maximum, at most two new attempts per recovery stage.
- Other errors are not given fresh budgets. Unknown requests stop immediately.
- Failures retain B1 in metrics and remain explicitly failed, never excluded.

Pilot promotion is checked without reading gold. Only endpoint changes are
permitted in existing request settings. Clinical inputs, upstream B1, prompts,
model/root, reference manifest and generation settings must match. Raw pilot
and recovery records/ledgers are fingerprinted. Pilot cost and the two old
failed attempts are counted; model calls for those 49 notes are not repeated.

Current directory:
  cat /scratch/yz705/clh_c_full_v2_latest_path.txt
Read progress:
  .venv/bin/python -m clh_c_full_20261128_v3.status --study-dir STUDY
Logs: STUDY/C08/console.log, STUDY/C24/console.log, STUDY/COV8/console.log
Each arm has queue_state.json, exit_code.txt, summary.json, raw attempts,
stage caches, records, failure history and sessions. Existing live workers
are protected by per-arm locks. Inspect failures before --retry-failed; it
cannot reset exhausted budgets. Never create a fresh study to bypass an
unconfirmed request.

After all workers finish:
  .venv/bin/python -m clh_c_full_20261128_v3.evaluate \
    --study-dir STUDY --output-dir STUDY/evaluation
Gold loads only in this separate evaluator. It reports four important metrics,
note/admission results, gross paired edits, patient bootstrap, actual new spend
and attributable per-method costs. Shared audit counted once; unknown usage
is unknown. Includes original pilot, its failed attempts, separate recovery
and all current attempts. Parallel worker times must not be added as elapsed
project time. Never sum attributable method totals as actual experiment spend.
Development intervals are exploratory, not held-out generalization evidence.

This release does not train weights, launch validation/test, change the split,
restart/stop servers, inspect GPUs, or commit results/private data to GitHub.
The original frozen CLH/B1 dependencies and installed v2 release are required.

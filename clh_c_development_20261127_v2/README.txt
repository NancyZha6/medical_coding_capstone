CLH development v2: lossless JSON encoding and a matched top8 control

This is a separate package. It never edits the v1 package or its prepared study.
The 49-note tokenizer probe found maximum compact input 55,866 versus 64,621
original tokens on a 65,536-token server. This verifies input feasibility only,
not successful generation or better coding performance.

Arms on the same fixed development cohort:
- C08: frozen baseline/audit, top8 tools, original Controller prompt, compact JSON.
- C24: frozen baseline/audit, top24 tools, same prompt and compact JSON as C08.
- COV8: unchanged v1 independent discovery/add-only subsystem, starting from B1.
C08 and C24 regenerate active Controller decisions; they never reuse original
noncompact B1 generations merely because tool objects match. Only a successful
matching v2 pilot may later be reused in a v2 full development run.

Compaction removes only JSON grammar whitespace outside strings. Parsed objects
are checked equal. Clinical text, every rule, every candidate, rule IDs, candidate
order and source IDs remain present. No note truncation or rule pruning occurs.
COV8 request encoding is unchanged. The system prompt is never compacted.

Run on an existing project with frozen B1/V1 dependencies installed:
  bash run_clh_c_v2_pilot_20261127.sh
The helper creates a fresh v2 directory, preflights all three arms, then launches
exactly TWO tmux queues in the existing clh_benchmark session:
  depth queue: C08 followed by C24 on port 6546
  discovery queue: COV8 on port 6547 concurrently
C24 is deliberately queued until C08 finishes successfully. A failed C08 blocks
C24; it is not silently skipped. The launcher does not start/stop model services,
inspect GPUs, or change their allocation. Both endpoints must already be idle
and serve the expected model with >=65,536 context. COV8 requires compact output
JSON server configuration; C08/C24 preserve the original B1 output policy.
Endpoints can be overridden with C24_API_URL and COV8_API_URL; C08 always shares
C24's endpoint for the matched comparison.

Current path:
  cat /scratch/yz705/clh_c_v2_pilot_latest_path.txt
Per-arm files: STUDY/ARM/queue_state.json, console.log, summary.json, exit_code.txt
C24's queued status before C08 completes is expected, not a stuck model call.
Requests, token usage, wall seconds, failures and stage cache files are separate.
Successful stages resume; ambiguous requests require inspection, not repetition.
No source/prompt/config hash may change after preparation.

After all three arms complete:
  .venv/bin/python -m clh_c_development_20261127_v2.evaluate \
    --study-dir STUDY --output-dir STUDY/evaluation
The evaluator alone loads the frozen development gold file. Runtime agents never
read gold or the list of 109 retrospectively identified candidate hits. It reports
four main metrics, admission unions, note results, patient-cluster bootstrap and
all recorded attempts including failures. Interpret these as development results.
The key comparisons are:
  C24 minus C08: retrieval-depth treatment under matched encoding
  C08 minus B1: encoding/control regeneration difference
  C24 minus B1: overall treatment, not pure retrieval depth
  COV8 minus B1: independent coverage/addition subsystem
Unknown usage is unknown, not zero. Shared Auditor is counted once per attributable
method cost. Actual new expenditure and attributable costs are not interchangeable.
Worker times from parallel queues must not be added as end-to-end elapsed time.

Full development remains manual after pilot inspection:
  .venv/bin/python -m clh_c_development_20261127_v2.run prepare \
    --cohort full --reuse-pilot PILOT_V2_STUDY --output-dir FRESH_FULL_DIRECTORY
All THREE pilot arms must be successful and fully accounted with matching hashes.
Then preflight all three full-study arms and launch with the v2 launcher. Do not
reuse v1 stages or invoke the old launch helper on a v2 directory. No full run,
validation or test launches automatically. No private patient files enter Git.

# Qwen3.8-27B CLH run

This folder contains the runner, adapter, checks, and prompt templates for the
thinking-disabled Qwen3.8-27B CLH run.

- Model ID: qwen38-27b
- vLLM API port: 6538
- Thinking: disabled through chat template kwargs
- Dataset: MDACE, expected 560 unique notes
- Seed: 1
- Temperature: 0
- Stage output budgets: Analyze 5,000; Locate 5,000; Verify 10,000; Assign 5,000
- Structured output: vLLM `structured_outputs.regex`, preserved by the Qwen adapter
- Launch: `bash run_qwen_structured_full.sh`
- Runner checks the 560-note count before starting.
- The run log and model outputs are stored on the lab server, not in this repository.

The reported final Assign metrics from the completed run were overall micro-F1
0.3571533561 and macro-F1 0.1490683556; contextual micro-F1 0.4933117032 and
macro-F1 0.2873493433. Contextual metrics score only gold codes retrieved by
Analyze and Locate; overall metrics are the end-to-end result.

Record the exact server-side run folder, elapsed time, and token totals alongside
the experiment report before citing those measurements. Do not commit clinical
notes, per-note responses, caches, checkpoints, or server metrics snapshots.

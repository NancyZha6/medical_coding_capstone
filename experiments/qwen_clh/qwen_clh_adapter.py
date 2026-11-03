"""Qwen-only adapter: preserve format constraints, log usage, keep CLH metrics."""
import json
import os
from functools import partial
from datetime import datetime, timezone
from pathlib import Path
import re
import httpx
import utils as exp_utils
from throughster.vllm.client import VllmOpenAiInterface
from throughster.core.constants import DEFAULT_LIMITS
from throughster.core.errors import CompletionError

ANALYZE_REGEX = r"<answer>\n?[^\s<>][^<>\r\n]*(\n[^\s<>][^<>\r\n]*)*\n?</answer>"
IDS_REGEX = r"<answer>(0|[1-9][0-9]{0,3}(,[1-9][0-9]{0,3})*)</answer>"


class QwenStructuredClient(VllmOpenAiInterface):
    def validate_request(self, data):
        constraint = data.get("structured_outputs")
        if not isinstance(constraint, dict) or constraint.get("regex") not in (ANALYZE_REGEX, IDS_REGEX):
            raise ValueError("Missing or unexpected Qwen CLH output constraint")
        request = super().validate_request(dict(data))
        # The installed Throughster VllmRequest silently drops this new API field.
        request["structured_outputs"] = dict(constraint)
        request["chat_template_kwargs"] = {"enable_thinking": False}
        return request

    def unpack_call(self, response):
        result = super().unpack_call(response)
        ledger = os.environ.get("QWEN_CLH_USAGE_FILE")
        if not ledger:
            raise RuntimeError("Usage ledger is not configured")
        event = {
            "received_utc": datetime.now(timezone.utc).isoformat(),
            "response_id": result.id,
            "model": result.model,
            "usage": result.usage.model_dump() if result.usage else None,
            "finish_reasons": [c.finish_reason for c in result.choices],
        }
        with open(ledger, "a", encoding="utf-8") as f:
            f.write(json.dumps(event) + "\n")
        # Never accept a truncated answer just because a permissive parser matches it.
        if any(c.finish_reason != "stop" for c in result.choices):
            raise CompletionError("Qwen pilot stopped: non-stop finish reason; inspect usage ledger")
        return result


def init_client_fn(provider, deployment, api_base, endpoint, use_cache, **kwargs):
    if provider != "vllm" or endpoint != "chat/completions" or use_cache:
        raise ValueError("This pilot requires vLLM chat completions with response cache disabled")
    return partial(QwenStructuredClient, api_base=api_base, endpoint=endpoint,
                   model_name=deployment, limits=DEFAULT_LIMITS,
                   timeout=httpx.Timeout(180.0, connect=10.0), cache=None)


def evaluate_and_dump_metrics(eval_data, trie, dump_path, file_prefix):
    """Use CLH's exact monitors with distinct files and a stage checkpoint."""
    dump_path = Path(dump_path)
    eval_data.save_to_disk(str(dump_path / f"{file_prefix}_checkpoint"))
    overall = exp_utils.TrieClassificationMonitor(trie=trie)
    contextual = exp_utils.TrieClassificationMonitor(trie=trie)
    overall.update(target_inputs=eval_data["targets"], pred_inputs=eval_data["output"])
    contextual.update(target_inputs=eval_data["subset_targets"], pred_inputs=eval_data["output"])
    metrics = {}
    for name, monitor in (("overall", overall), ("contextual", contextual)):
        metrics[name] = {k: v.item() if isinstance(v, exp_utils.torch.Tensor) else v
                         for k, v in monitor.get().items()}
        (dump_path / f"{file_prefix}_{name}_metrics.json").write_text(json.dumps(metrics[name], indent=2))
    cols = set(exp_utils._get_dataset(eval_data).column_names) - {
        "aid", "note_type", "output", "targets", "response"}
    (dump_path / f"{file_prefix}_responses.json").write_text(
        json.dumps(eval_data.remove_columns(list(cols)).to_list()))
    print(f"[{file_prefix}] {json.dumps(metrics)}", flush=True)
    return metrics

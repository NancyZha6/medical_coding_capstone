"""Direct MDACE baseline: preflight, run, or evaluate against CLH references."""

import argparse
from collections import OrderedDict
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import urllib.error
import urllib.request

from llm_baseline_preflight import INSTRUCTIONS


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def save(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def request(url, payload=None, timeout=30):
    data = None if payload is None else json.dumps(payload).encode()
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as response:
        return response.read().decode()


def messages(note, instructions, mode):
    if mode == "system-user":
        return [{"role": "system", "content": instructions}, {"role": "user", "content": note}]
    return [{"role": "user", "content": instructions + "\n\n<clinical_note>\n" + note
             + "\n</clinical_note>"}]


def parse_codes(content):
    # Deliberately do not extract codes from reasoning or repair arbitrary output.
    text = content.strip()
    lines = text.splitlines()
    if (len(lines) >= 3 and lines[0].strip().lower() in ("```", "```json")
            and lines[-1].strip() == "```"):
        text = "\n".join(lines[1:-1])
    codes = json.loads(text)
    if not isinstance(codes, list) or not all(isinstance(c, str) for c in codes):
        raise ValueError("Expected a JSON list of strings")
    return sorted(set(c.strip().upper() for c in codes if c.strip()))


def read_records(path):
    records = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            if row["aid"] in records:
                raise ValueError("Duplicate saved record ID")
            records[row["aid"]] = row
    return records


def partition_rows(rows, excluded, count, index):
    remaining = [r for r in rows if r["aid"] not in excluded]
    return remaining[index::count]


def token_summary(records):
    usages = [r["usage"] for r in records.values() if isinstance(r.get("usage"), dict)]
    prompt = sum(u.get("prompt_tokens", 0) for u in usages)
    completion = sum(u.get("completion_tokens", 0) for u in usages)
    return {"records": len(records), "requests_with_usage": len(usages),
            "requests_without_usage": len(records) - len(usages),
            "prompt_tokens": prompt, "completion_tokens": completion,
            "total_tokens": prompt + completion,
            "note": "API-reported usage, including returned responses that failed parsing. Missing usage is unknown, not zero. No automatic retries; no cache used by this runner."}


def server_totals(text, model):
    import re
    totals = {}
    for name in ("prompt_tokens_total", "generation_tokens_total"):
        values = []
        for line in text.splitlines():
            if re.match(r"^vllm:" + name + r"(?:\{|\s)", line):
                if 'model_name="' + model + '"' in line:
                    values.append(float(line.split()[-1]))
        if not values:
            raise ValueError("Missing model-specific server token counter: " + name)
        totals[name] = sum(values)
    return totals


def evaluate(rows, records, trie, output):
    from utils import TrieClassificationMonitor

    expected = {r["aid"] for r in rows}
    if set(records) != expected:
        raise ValueError("Evaluation requires exactly one saved result per selected record")
    monitor = TrieClassificationMonitor(trie=trie)
    unknown = 0
    failures = 0
    # Batch updates avoid constructing a full dataset-by-vocabulary tensor at once.
    for start in range(0, len(rows), 16):
        batch = rows[start:start + 16]
        predictions = []
        for row in batch:
            result = records[row["aid"]]
            failures += result["status"] != "ok"
            codes = result["codes"] if result["status"] == "ok" else []
            unknown += sum(c not in trie for c in codes)
            predictions.append(codes)
        monitor.update(target_inputs=[r["targets"] for r in batch], pred_inputs=predictions)
    keys = ["f1_micro", "f1_macro", "precision", "recall", "accuracy", "specificity"]
    metrics = {k: float(v) for k, v in monitor.get().items() if k in keys}
    metrics.update({"records": len(rows), "failed_records": failures,
                    "out_of_vocabulary_predictions": unknown,
                    "scoring": "CLH overall targets; failed records scored with empty predictions. CLH ignores predicted codes outside its scoring vocabulary. Accuracy is exact set match. No contextual metric calculated."})
    save(output / "metrics.json", metrics)
    print(json.dumps(metrics, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["preflight", "run", "evaluate", "rescore", "merge"])
    parser.add_argument("--repo", default=".")
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--served-model", required=True)
    parser.add_argument("--base-url", default="http://127.0.0.1:6540/v1")
    parser.add_argument("--dataset", default="mdace-icd10cm")
    parser.add_argument("--split", choices=["all", "train", "validation", "test"], default="all")
    parser.add_argument("--limit", type=int, help="First N records, for explicit smoke tests only")
    parser.add_argument("--include-aids", nargs="+", help="Run only these exact record IDs")
    parser.add_argument("--context-length", required=True, type=int)
    parser.add_argument("--max-output-tokens", type=int, default=1024)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--timeout", type=int, default=600)
    parser.add_argument("--message-mode", choices=["system-user", "user-only"], default="system-user")
    parser.add_argument("--thinking", choices=["default", "on", "off"], default="default")
    parser.add_argument("--reasoning-effort")
    parser.add_argument("--prompt-file", type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--exclude-results", type=Path,
                        help="Frozen previous run directory; exclude every saved ID")
    parser.add_argument("--merge-from", nargs="+", type=Path)
    args = parser.parse_args()
    if not 0 < args.max_output_tokens < args.context_length:
        parser.error("Require 0 < output budget < context length")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if args.include_aids and len(set(args.include_aids)) != len(args.include_aids):
        parser.error("--include-aids contains duplicate IDs")
    if args.include_aids and (args.limit is not None or args.shard_count != 1 or args.exclude_results):
        parser.error("--include-aids cannot be combined with --limit or sharding")
    if args.temperature < 0 or not 0 < args.top_p <= 1:
        parser.error("Invalid sampling settings")
    if args.shard_count < 1 or not 0 <= args.shard_index < args.shard_count:
        parser.error("Invalid shard count/index")
    if args.mode == "merge" and (not args.merge_from or args.shard_count != 1 or args.exclude_results):
        parser.error("merge needs --merge-from and an unsharded full population")
    repo = Path(args.repo).resolve()
    if not (repo / "src/dataloader").is_dir():
        parser.error("--repo must be a prepared CLH repository")
    sys.path[:0] = [str(repo / "src"), str(repo / "experiments")]
    os.umask(0o077)
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    # Prevent simultaneous runners from duplicating requests or corrupting results.
    import fcntl
    with (output / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        start_utc = datetime.now(timezone.utc)
        start_clock = time.monotonic()
        completed = False
        timing_path = output / ("timing_" + start_utc.strftime("%Y%m%dT%H%M%S%fZ") + ".json")
        timing = {"mode": args.mode, "started_utc": start_utc.isoformat(), "finished_utc": None,
                  "elapsed_seconds": None, "completed_normally": False}
        save(timing_path, timing)
        try:
            execute(args, output)
            completed = True
        finally:
            timing.update({"finished_utc": datetime.now(timezone.utc).isoformat(),
                           "elapsed_seconds": time.monotonic() - start_clock,
                           "completed_normally": completed})
            save(timing_path, timing)


def execute(args, output):
    import datasets
    import dataloader
    import transformers
    from dataloader.base import DatasetConfig
    from dataloader.interface import load_dataset
    import utils as exp_utils

    instructions = args.prompt_file.read_text(encoding="utf-8") if args.prompt_file else INSTRUCTIONS
    config = dict(dataloader.DATASET_CONFIGS[args.dataset])
    config["split"] = None if args.split == "all" else args.split
    data = load_dataset(DatasetConfig(**config))
    splits = {k: len(v) for k, v in data.items()} if isinstance(data, datasets.DatasetDict) else {args.split: len(data)}
    # Reuse the same CMS year, target filtering and full scoring vocabulary as CLH.
    xml_trie = exp_utils.build_icd_trie(year=2022)
    data = exp_utils.format_dataset(data, xml_trie, False)
    if args.limit:
        data = data.select(range(min(args.limit, len(data))))
    rows = [dict(r) for r in data]
    if args.include_aids:
        requested = set(args.include_aids)
        available = {str(r["aid"]) for r in rows}
        missing = requested - available
        if missing:
            raise ValueError("Requested record IDs not found: " + ", ".join(sorted(missing)))
        rows = [r for r in rows if str(r["aid"]) in requested]
    if not rows or len({r["aid"] for r in rows}) != len(rows):
        raise ValueError("Empty dataset or duplicate record IDs")
    trie = OrderedDict((code, i) for i, code in enumerate(sorted(xml_trie.lookup), 1))
    tokenizer = transformers.AutoTokenizer.from_pretrained(args.model_path, local_files_only=True)
    template_kwargs = {}
    if args.thinking != "default":
        template_kwargs["enable_thinking"] = args.thinking == "on"
    if args.reasoning_effort:
        template_kwargs["reasoning_effort"] = args.reasoning_effort
    settings = {"model_path": str(Path(args.model_path).resolve()), "served_model": args.served_model,
                "base_url": args.base_url, "dataset": args.dataset, "split": args.split,
                "limit": args.limit, "include_aids": sorted(args.include_aids) if args.include_aids else None,
                "context_length": args.context_length,
                "max_output_tokens": args.max_output_tokens, "temperature": args.temperature,
                "top_p": args.top_p, "seed": args.seed, "message_mode": args.message_mode,
                "instructions": instructions, "template_kwargs": template_kwargs,
                "template_sha256": digest(tokenizer.chat_template),
                "dataset_sha256": digest([(r["aid"], r["note"], r["targets"]) for r in rows]),
                "vocabulary_sha256": digest(list(trie)), "cms_year": 2022,
                "versions": {"transformers": transformers.__version__, "datasets": datasets.__version__}}
    full_digest = settings["dataset_sha256"]
    comparison_keys = ["model_path", "served_model", "dataset", "split", "limit", "include_aids",
                       "context_length", "max_output_tokens", "temperature", "top_p",
                       "seed", "message_mode", "instructions", "template_kwargs",
                       "template_sha256", "vocabulary_sha256", "cms_year", "versions"]
    def check_source(folder):
        source = json.loads((folder / "config.json").read_text())
        if any(source.get(k) != settings[k] for k in comparison_keys):
            raise ValueError("Source inference/scoring settings differ: " + str(folder))
        if source.get("full_dataset_sha256", source["dataset_sha256"]) != full_digest:
            raise ValueError("Source full dataset differs: " + str(folder))
    if args.mode == "merge":
        merged = {}
        for folder in args.merge_from:
            check_source(folder)
            incoming = read_records(folder / "predictions.jsonl")
            if set(merged) & set(incoming):
                raise ValueError("Overlapping record IDs across sources")
            merged.update(incoming)
        if set(merged) != {r["aid"] for r in rows}:
            raise ValueError("Merged results have missing or extra records")
        if (output / "predictions.jsonl").exists():
            raise ValueError("Merged results already exist; choose new directory")
        save(output / "config.json", settings)
        save(output / "merge_sources.json", [str(p.resolve()) for p in args.merge_from])
        with (output / "predictions.jsonl").open("x", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(merged[row["aid"]]) + "\n")
        evaluate(rows, merged, trie, output)
        save(output / "token_summary.json", token_summary(merged))
        return
    if args.shard_count != 1 or args.exclude_results:
        excluded = {}
        if args.exclude_results:
            check_source(args.exclude_results)
            # Fail if the original writer is still active. All workers must use
            # the same frozen prefix to make the remaining partitions stable.
            import fcntl
            with (args.exclude_results / ".lock").open("a") as source_lock:
                fcntl.flock(source_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                excluded = read_records(args.exclude_results / "predictions.jsonl")
        if not set(excluded).issubset({r["aid"] for r in rows}):
            raise ValueError("Excluded source has unknown IDs")
        settings.update({"full_dataset_sha256": full_digest,
                         "excluded_results_sha256": digest(excluded),
                         "shard_count": args.shard_count, "shard_index": args.shard_index})
        rows = partition_rows(rows, excluded, args.shard_count, args.shard_index)
        if not rows:
            raise ValueError("Empty shard; no work needed")
        settings["dataset_sha256"] = digest([(r["aid"], r["note"], r["targets"]) for r in rows])
    config_path = output / "config.json"
    if config_path.exists() and json.loads(config_path.read_text()) != settings:
        raise ValueError("Run configuration/data changed. Choose a new output directory.")
    save(config_path, settings)
    records = read_records(output / "predictions.jsonl")
    if not set(records).issubset({r["aid"] for r in rows}):
        raise ValueError("Saved predictions contain unexpected IDs")
    if args.mode == "rescore":
        # Write derived results separately; never change the original response log.
        derived = output / "rescored_json_fence_v1"
        derived.mkdir(exist_ok=False)
        for result in records.values():
            if result.get("finish_reason") != "stop":
                continue
            try:
                content = result["response"]["choices"][0]["message"].get("content") or ""
                result["codes"] = parse_codes(content)
                result["status"] = "ok"
                result.pop("error", None)
            except (ValueError, KeyError, IndexError, TypeError):
                result["status"] = "error"
                result["codes"] = []
        save(derived / "parser_policy.json", {
            "version": "json_fence_v1",
            "policy": "JSON string list, optionally inside one complete json/unlabeled Markdown fence; no prose extraction. Only finish_reason=stop is parsed.",
            "source": str(output), "inference_requests": 0,
        })
        with (derived / "predictions.jsonl").open("x", encoding="utf-8") as handle:
            for result in records.values():
                handle.write(json.dumps(result) + "\n")
        evaluate(rows, records, trie, derived)
        save(derived / "token_summary.json", token_summary(records))
        print("Rescored results:", derived)
        return
    if args.mode == "evaluate":
        evaluate(rows, records, trie, output)
        save(output / "token_summary.json", token_summary(records))
        return
    lengths = [len(tokenizer.apply_chat_template(messages(r["note"], instructions, args.message_mode),
                   tokenize=True, add_generation_prompt=True, **template_kwargs)) for r in rows]
    over = sum(n + args.max_output_tokens > args.context_length for n in lengths)
    preflight = {"records": len(rows), "original_split_counts": splits,
                 "maximum_input_tokens": max(lengths), "over_budget": over,
                 "output_reserve": args.max_output_tokens, "context_length": args.context_length}
    save(output / "preflight.json", preflight)
    print(json.dumps(preflight, indent=2))
    if args.mode == "preflight":
        return
    if over:
        raise ValueError("Overlength notes found. No inference sent. Agree on a long-note policy first.")
    models = json.loads(request(args.base_url.rstrip("/") + "/models"))
    match = next((m for m in models["data"] if m["id"] == args.served_model), None)
    if not match:
        raise ValueError("Requested served model not found")
    if match.get("max_model_len", args.context_length) < args.context_length:
        raise ValueError("Actual server context is shorter than configured")
    interval = output / ("interval_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"))
    interval.mkdir()
    metrics_url = args.base_url.rstrip("/").removesuffix("/v1") + "/metrics"
    # Snapshot failure before inference is fatal, preventing unmeasured launches.
    before = request(metrics_url)
    before_counts = server_totals(before, args.served_model)
    (interval / "before.prom").write_text(before)
    try:
        with (output / "predictions.jsonl").open("a", encoding="utf-8") as handle:
            for index, row in enumerate(rows):
                if row["aid"] in records:
                    continue
                started = time.monotonic()
                result = {"aid": row["aid"], "status": "error", "codes": [], "usage": None}
                payload = {"model": args.served_model,
                           "messages": messages(row["note"], instructions, args.message_mode),
                           "temperature": args.temperature, "top_p": args.top_p,
                           "max_tokens": args.max_output_tokens, "seed": args.seed,
                           "stream": False}
                if template_kwargs:
                    payload["chat_template_kwargs"] = template_kwargs
                try:
                    response = json.loads(request(args.base_url.rstrip("/") + "/chat/completions", payload, args.timeout))
                    result["response"] = response
                    result["usage"] = response.get("usage")
                    choice = response["choices"][0]
                    result["finish_reason"] = choice.get("finish_reason")
                    if choice.get("finish_reason") != "stop":
                        raise ValueError("Response did not finish normally")
                    result["codes"] = parse_codes(choice["message"].get("content") or "")
                    result["status"] = "ok"
                except (ValueError, KeyError, IndexError, TypeError) as error:
                    result["error"] = type(error).__name__
                except (urllib.error.URLError, TimeoutError, OSError):
                    # Do not blindly retry a possibly processed request. Resume later.
                    raise RuntimeError("Request failed; server usage may include an unrecorded attempt. Inspect interval counters before resuming.") from None
                result["elapsed_seconds"] = time.monotonic() - started
                handle.write(json.dumps(result) + "\n")
                handle.flush()
                os.fsync(handle.fileno())
                records[row["aid"]] = result
                save(output / "token_summary.json", token_summary(records))
                print(f"{index + 1}/{len(rows)} status={result['status']}", flush=True)
    finally:
        try:
            after = request(metrics_url)
            (interval / "after.prom").write_text(after)
            after_counts = server_totals(after, args.served_model)
            delta = {k: after_counts[k] - before_counts[k] for k in before_counts}
            delta["total_tokens"] = sum(delta.values())
            delta["valid_nonnegative"] = all(v >= 0 for v in delta.values())
            delta["warning"] = "Valid attribution requires a dedicated server and no counter resets. Do not add these counts to API token totals. Intervals exclude requests made before this runner started."
            save(interval / "server_token_delta.json", delta)
        except (urllib.error.URLError, TimeoutError, OSError, ValueError):
            print("WARNING: final server snapshot failed; API usage remains saved", file=sys.stderr)
        save(output / "token_summary.json", token_summary(records))
    evaluate(rows, records, trie, output)


if __name__ == "__main__":
    main()

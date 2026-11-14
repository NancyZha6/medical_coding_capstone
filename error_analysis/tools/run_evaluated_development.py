"""Fresh development-wide review of baseline ICD-10-CM notes only.

Uses the tested v2 source-passage engine uniformly, without importing old results
or old run costs. All clinical inputs come from manifest-matched baseline notes.
"""
import argparse
from collections import Counter
import fcntl
import json
import os
from pathlib import Path

import httpx
import retry_failed_development as engine
from common import AnalysisFailure, atomic_json, digest, prepare_cases, write_jsonl

ROOT = Path(__file__).resolve().parents[1]
METHOD = "fresh_development_evaluated_source_passage_refs_v2"
DEFAULTS = {
    "predictions": None, "notes": None, "manifest": None,
    "base_url": "http://127.0.0.1:6546/v1", "model": "qwen38-27b",
    "expected_model_root": "/netapp3/raw_data3/share/llm_public_host/Qwen3.8-27B",
    "initial_output_tokens": 8192, "max_output_tokens": 30000,
    "min_output_tokens": 2048, "max_attempts": 3, "timeout": 1800,
    "expected_admissions": 183, "expected_notes": 355,
}


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    for name in DEFAULTS:
        kind = int if name in {"initial_output_tokens", "max_output_tokens", "min_output_tokens", "max_attempts", "expected_admissions", "expected_notes"} else float if name == "timeout" else str
        parser.add_argument("--" + name.replace("_", "-"), type=kind)
    parser.add_argument("--preflight-only", action="store_true", help="Server token checks only; no generation")
    parser.add_argument("--dry-run", action="store_true", help="Offline scope/alignment checks; no server access")
    parser.add_argument("--report-only", action="store_true", help="Offline replay and validation of saved results")
    parser.add_argument("--retry-failed", action="store_true")
    args = parser.parse_args()
    path = args.output_dir / "config.json"
    prior = json.loads(path.read_text()) if path.exists() else None
    if prior is not None and prior.get("method") != METHOD:
        parser.error("Output belongs to a different protocol; use a new output folder")
    saved = prior["settings"] if prior is not None else {}
    for key, default in DEFAULTS.items():
        if getattr(args, key) is None:
            setattr(args, key, saved.get(key, default))
    for key in ("predictions", "notes", "manifest"):
        if getattr(args, key) is None:
            parser.error(f"--{key} is required for a new experiment")
        setattr(args, key, str(Path(getattr(args, key)).resolve()))
    args.base_url = args.base_url.rstrip("/")
    if not args.base_url.endswith("/v1") or not 1 <= args.min_output_tokens <= args.initial_output_tokens <= args.max_output_tokens or args.max_attempts < 1 or args.timeout <= 0:
        parser.error("Invalid URL, token budgets, retries or timeout")
    if args.expected_admissions < 1 or args.expected_notes < 1:
        parser.error("Expected admission/note counts must be positive")
    if sum((args.preflight_only, args.dry_run, args.report_only)) > 1:
        parser.error("Choose only one check-only mode")
    return args


def configuration(args):
    settings = {key: getattr(args, key) for key in DEFAULTS}
    settings.update(split="development", limit=0, admission_ids=None,
                    note_scope="evaluated", code_descriptions=None,
                    thinking={"enable_thinking": False}, temperature=0, top_p=1, seed=1)
    selected, cases, errors = prepare_cases(settings)
    if errors:
        raise ValueError("Source alignment failed; no inference started")
    note_count = sum(len(case["notes"]) for case in cases.values())
    if len(selected) != args.expected_admissions or note_count != args.expected_notes:
        raise ValueError(f"Scope count mismatch: {len(selected)} admissions / {note_count} notes; expected {args.expected_admissions} / {args.expected_notes}")
    system = engine.system_prompt(ROOT)
    files = [Path(__file__), Path(engine.__file__), ROOT / "scripts/common.py", ROOT / "scripts/validate_outputs.py"]
    config = {"method": METHOD, "settings": settings,
              "model": args.model, "expected_model_root": args.expected_model_root,
              "pending_admissions": selected, "input_hashes": {a: digest(cases[a]) for a in selected},
              "system_prompt_hash": digest(system),
              "code_hash": digest({p.name: p.read_text() for p in files}),
              "inherited_results": 0, "prior_run_tokens_included": False}
    return config, selected, cases, system


def report(output, config, selected, cases):
    valid, invalid = engine.validate_retry(output, config, cases)
    usage = engine.totals(output)
    counts = Counter()
    admissions = Counter()
    statuses = Counter()
    for row in valid.values():
        analysis = row["analysis"]
        statuses[analysis["review_status"]] += 1
        counts.update(i["error_type"] for i in analysis["issues"])
        admissions.update({i["error_type"] for i in analysis["issues"]})
    missing = [a for a in selected if a not in valid]
    summary = {"method": METHOD, "note_scope": "evaluated", "experiment_scope": "development",
               "selected_admissions": len(selected), "input_notes": sum(len(c["notes"]) for c in cases.values()),
               "successfully_analyzed": len(valid), "failed_or_incomplete": len(missing),
               "missing_admission_ids": missing, "invalid_saved_results": invalid,
               "admissions_with_potential_issues": sum(bool(r["analysis"]["issues"]) for r in valid.values()),
               "review_status_counts": dict(statuses), "potential_issue_counts": dict(counts),
               "admissions_by_error_type": dict(admissions), "total_potential_issues": sum(counts.values()),
               "tokens_all_recorded_attempts": usage["tokens"],
               "sent_attempts_without_usage": usage["sent_attempts_without_usage"],
               "failed_attempt_counts": usage["failure_counts"],
               "inference_run_wall_seconds_sum": usage["inference_run_wall_seconds_sum"],
               "preflight_wall_seconds_sum": usage["preflight_wall_seconds_sum"],
               "unfinished_sessions": usage["unfinished_sessions"], "inherited_results": 0,
               "prior_run_tokens_included": False,
               "interpretation": "Fresh uniform source-reference analysis of baseline-evaluated development notes. Potential issues are not confirmed errors. Counts use validated admissions; no coding F1 is computed. Tokens include every attempt in this new run only; missing usage is unknown. Runtime sums this run's sessions, excluding idle gaps and offline postprocessing."}
    write_jsonl(output / "results.jsonl", [valid[a] for a in selected if a in valid])
    attempts = [json.loads(p.read_text()) for p in sorted((output / "attempts").glob("*.json"))]
    write_jsonl(output / "raw_responses.jsonl", attempts)
    write_jsonl(output / "failures.jsonl", [r for r in attempts if r["status"] != "ok"])
    atomic_json(output / "summary.json", summary)
    atomic_json(output / "validation_report.json", {
        "selected_admissions": len(selected), "valid_results": len(valid),
        "invalid_results": invalid, "missing_admission_ids": missing,
        "note_scope": "evaluated", "input_notes": summary["input_notes"]})
    return summary


def main():
    args = arguments()
    os.umask(0o077)
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True, mode=0o700)
    with (output / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        config, selected, cases, system = configuration(args)
        path = output / "config.json"
        if path.exists() and json.loads(path.read_text()) != config:
            raise ValueError("Inputs or code/configuration changed; use a new output folder")
        if not path.exists():
            atomic_json(path, config)
            (output / "system_prompt.txt").write_text(system)
        for name in ("attempts", "records", "sessions", "catalogues"):
            (output / name).mkdir(exist_ok=True)
        atomic_json(output / "input_membership.json", {
            "note_scope": "evaluated", "split": "development",
            "note_ids_by_admission": {a: [n["note_id"] for n in cases[a]["notes"]] for a in selected}})
        print(json.dumps({"selected_admissions": len(selected),
                          "input_notes": sum(len(c["notes"]) for c in cases.values()),
                          "note_scope": "evaluated", "thinking": False,
                          "inherited_results": 0}), flush=True)
        failure = None
        try:
            if not (args.report_only or args.dry_run):
                engine.infer(args, output, config, selected, {}, cases, system)
        except (AnalysisFailure, ValueError, httpx.HTTPError) as exc:
            failure = type(exc).__name__
        finally:
            summary = report(output, config, selected, cases)
        print(json.dumps({key: summary[key] for key in ("successfully_analyzed", "failed_or_incomplete", "tokens_all_recorded_attempts", "invalid_saved_results")}, indent=2))
        print(f"Results folder: {output}")
        if failure:
            print(f"Stopped: {failure}; inspect saved logs and attempts before retrying")
            return 1
        if args.preflight_only:
            return int(bool(json.loads((output / "preflight_plan.json").read_text())["needs_larger_context"]))
        if args.dry_run:
            return 0
        return int(bool(summary["failed_or_incomplete"] or summary["invalid_saved_results"]))


if __name__ == "__main__":
    raise SystemExit(main())

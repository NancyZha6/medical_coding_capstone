"""One-case rescue with finite evidence-ID decoding; original run stays read-only."""
import argparse
from collections import Counter
import fcntl
import hashlib
import importlib
import json
import os
from pathlib import Path
import re
import sys
from types import SimpleNamespace

METHOD = "evaluated_reference_enum_rescue_v1"


def finite_schema(base_schema, case, catalogue):
    schema = base_schema(case)
    refs, _ = catalogue(case)
    allowed = [ref for ref, span in refs.items() if span["quote"].strip()]
    if not allowed:
        raise ValueError("No nonempty source passages")
    for branch in schema["properties"]["issues"]["items"]["anyOf"]:
        branch["properties"]["evidence_refs"]["items"] = {"type": "string", "enum": allowed}
    return schema


def diagnostics(source, admission, refs):
    rows = []
    for path in sorted((source / "attempts").glob("*.json")):
        row = json.loads(path.read_text())
        if row["admission_id"] != admission:
            continue
        unknown = set()
        malformed = False
        try:
            value = json.loads(row["raw_response"]["choices"][0]["message"]["content"])
            for issue in value.get("issues", []):
                chosen = issue.get("evidence_refs")
                if not isinstance(chosen, list):
                    malformed = True
                    continue
                for ref in chosen:
                    if not isinstance(ref, str) or ref not in refs:
                        unknown.add(ref if isinstance(ref, str) and re.fullmatch(r"N\d+P\d+", ref) else "<non-reference-format>")
        except (KeyError, ValueError, TypeError, AttributeError):
            malformed = True
        rows.append({"attempt_id": row["attempt_id"], "status": row["status"],
                     "finish_reason": row.get("finish_reason"),
                     "unknown_references": sorted(unknown), "malformed_wire": malformed,
                     "started_utc": row.get("started_utc")})
    return sorted(rows, key=lambda row: row.get("started_utc") or "")


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent-run", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--code-dir", type=Path)
    parser.add_argument("--admission-id")
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--report-only", action="store_true")
    parser.add_argument("--retry-failed", action="store_true")
    args = parser.parse_args()
    prior_path = args.output_dir / "rescue_config.json"
    prior = json.loads(prior_path.read_text()) if prior_path.exists() else {}
    if prior and prior.get("method") != METHOD:
        parser.error("Existing directory belongs to another protocol")
    args.parent_run = Path(args.parent_run or prior.get("parent_run", ""))
    if str(args.parent_run) == ".":
        parser.error("--parent-run is required for a new rescue")
    args.code_dir = Path(args.code_dir or prior.get("code_dir", "/scratch/yz705/projects/CLH_reproduction/error_analysis_evaluated_v1"))
    args.admission_id = str(args.admission_id or prior.get("target_admission", "164964"))
    if args.preflight_only and args.report_only:
        parser.error("Choose one check-only mode")
    return args


def merge(source, output, config, selected, parent, cases, engine):
    rescued, invalid = engine.validate_retry(output, config, cases)
    combined = {**parent, **rescued}
    before, after = engine.totals(source), engine.totals(output)
    counts, admission_counts, statuses = Counter(), Counter(), Counter()
    for row in combined.values():
        analysis = row["analysis"]
        statuses[analysis["review_status"]] += 1
        counts.update(i["error_type"] for i in analysis["issues"])
        admission_counts.update({i["error_type"] for i in analysis["issues"]})
    result = {"method": METHOD, "note_scope": "evaluated", "input_notes": sum(len(c["notes"]) for c in cases.values()),
              "selected_admissions": len(selected), "preserved_parent_valid_results": len(parent),
              "new_valid_results": len(rescued), "successfully_analyzed": len(combined),
              "failed_or_incomplete": len(selected) - len(combined),
              "missing_admission_ids": [a for a in selected if a not in combined],
              "invalid_rescue_records": invalid,
              "admissions_with_potential_issues": sum(bool(r["analysis"]["issues"]) for r in combined.values()),
              "review_status_counts": dict(statuses), "potential_issue_counts": dict(counts),
              "admissions_by_error_type": dict(admission_counts), "total_potential_issues": sum(counts.values()),
              "parent_run_usage": before, "rescue_run_usage": after,
              "tokens_all_recorded_attempts": {k: before["tokens"][k] + after["tokens"][k] for k in before["tokens"]},
              "sent_attempts_without_usage": before["sent_attempts_without_usage"] + after["sent_attempts_without_usage"],
              "inference_run_wall_seconds_sum": before["inference_run_wall_seconds_sum"] + after["inference_run_wall_seconds_sum"],
              "interpretation": "Evaluated-note analyses with a separately recorded finite-reference-schema rescue. Same notes and clinical prompt; one case has stricter decoding. Original attempts and failures are retained, costs counted once. No clinical judgments, unknown references or evidence are silently repaired."}
    engine.write_jsonl(output / "combined_results.jsonl", [dict(combined[a], result_origin="finite_enum_rescue" if a in rescued else "parent_validated") for a in selected if a in combined])
    engine.atomic_json(output / "combined_summary.json", result)
    engine.atomic_json(output / "validation_report.json", {
        "selected_admissions": len(selected), "valid_results": len(combined),
        "invalid_rescue_records": invalid, "missing_admission_ids": result["missing_admission_ids"]})
    return result


def main():
    args = arguments()
    os.umask(0o077)
    source, output, code = args.parent_run.resolve(), args.output_dir.resolve(), args.code_dir.resolve()
    if source == output or source in output.parents or output in source.parents:
        raise ValueError("Use a separate output folder, not inside the original run")
    sys.path.insert(0, str(code / "tools"))
    full = importlib.import_module("run_evaluated_development")
    if Path(full.__file__).resolve().parents[1] != code:
        raise ValueError("Loaded code directory differs from requested frozen package")
    engine = full.engine
    output.mkdir(parents=True, exist_ok=True, mode=0o700)
    with (source / ".lock").open("a") as parent_lock, (output / ".lock").open("a") as lock:
        fcntl.flock(parent_lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        original = json.loads((source / "config.json").read_text())
        candidate, selected, cases, system = full.configuration(SimpleNamespace(**original["settings"]))
        if candidate != original:
            raise ValueError("Parent inputs, code or prompt changed; no rescue started")
        parent, invalid = engine.validate_retry(source, original, cases)
        if invalid:
            raise ValueError("Original run contains invalid saved records")
        pending = [a for a in selected if a not in parent]
        if pending != [args.admission_id]:
            raise ValueError(f"Expected only target {args.admission_id} to be missing; found {pending}")
        refs, _ = engine.catalogue(cases[args.admission_id])
        allowed = [r for r, span in refs.items() if span["quote"].strip()]
        config = {"method": METHOD, "parent_run": str(source), "code_dir": str(code),
                  "parent_config_hash": engine.digest(original),
                  "parent_record_hashes": {a: engine.digest(row) for a, row in parent.items()},
                  "target_admission": args.admission_id, "pending_admissions": pending,
                  "model": original["model"], "expected_model_root": original["expected_model_root"],
                  "input_hashes": original["input_hashes"], "system_prompt_hash": engine.digest(system),
                  "allowed_reference_ids": allowed,
                  "rescue_code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
        config_path = output / "rescue_config.json"
        if config_path.exists() and json.loads(config_path.read_text()) != config:
            raise ValueError("Rescue configuration changed; choose a new rescue folder")
        if not config_path.exists():
            engine.atomic_json(config_path, config)
            (output / "system_prompt.txt").write_text(system)
        for name in ("attempts", "records", "sessions", "catalogues"):
            (output / name).mkdir(exist_ok=True)
        engine.atomic_json(output / "parent_failure_diagnostics.json", {
            "admission_id": args.admission_id, "available_reference_count": len(allowed),
            "attempts": diagnostics(source, args.admission_id, refs)})
        original_schema = engine.wire_schema
        engine.wire_schema = lambda case: finite_schema(original_schema, case, engine.catalogue)
        engine.atomic_json(output / "generation_schema.json", engine.wire_schema(cases[args.admission_id]))
        settings = original["settings"]
        run_args = SimpleNamespace(**{k: settings[k] for k in ("base_url", "initial_output_tokens", "max_output_tokens", "min_output_tokens", "max_attempts", "timeout")},
                                   preflight_only=args.preflight_only, retry_failed=args.retry_failed)
        failure = None
        try:
            if not args.report_only:
                engine.infer(run_args, output, config, pending, {}, cases, system)
        except (ValueError, full.AnalysisFailure, full.httpx.HTTPError) as exc:
            failure = type(exc).__name__
        finally:
            engine.wire_schema = original_schema
            summary = merge(source, output, config, selected, parent, cases, engine)
        print(json.dumps({k: summary[k] for k in ("preserved_parent_valid_results", "new_valid_results", "successfully_analyzed", "failed_or_incomplete", "invalid_rescue_records", "tokens_all_recorded_attempts")}, indent=2))
        print(f"Rescue and combined results folder: {output}")
        if failure:
            print(f"Stopped: {failure}; inspect saved attempt/preflight records")
            return 1
        if args.preflight_only:
            return int(bool(json.loads((output / "preflight_plan.json").read_text())["needs_larger_context"]))
        return int(bool(summary["failed_or_incomplete"] or summary["invalid_rescue_records"]))


if __name__ == "__main__":
    raise SystemExit(main())

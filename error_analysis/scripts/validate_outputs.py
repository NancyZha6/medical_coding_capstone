"""Recheck saved analyses against the original allowed inputs, without inference."""
import argparse
import fcntl
import json
import os

from pathlib import Path
from common import AnalysisFailure, atomic_json, digest, prepare_cases, validate_analysis


def validate_experiment(output):
    config = json.loads((output / "config.json").read_text())["experiment"]
    selected, cases, failures = prepare_cases(config["settings"])
    if selected != config["admission_ids"] or {key: digest(case) for key, case in cases.items()} != config["input_hashes"]:
        raise AnalysisFailure("input_changed", "Original data or selected admission inputs changed")
    valid, invalid = {}, {}
    for path in sorted((output / "records").glob("*.json")):
        try:
            record = json.loads(path.read_text())
            admission = record["metadata"]["admission_id"]
            if admission not in cases or admission != path.stem or admission in valid:
                raise AnalysisFailure("checkpoint_error", "Unexpected or duplicate saved admission")
            meta = record["metadata"]
            if meta["status"] != "ok" or meta["finish_reason"] != "stop" or meta["input_hash"] != digest(cases[admission]) or meta["config_hash"] != digest(config["settings"]):
                raise AnalysisFailure("checkpoint_error", "Saved metadata does not match the experiment")
            validate_analysis(record["analysis"], cases[admission])
            valid[admission] = record
        except AnalysisFailure as exc:
            invalid[path.stem] = exc.kind
        except (ValueError, KeyError, TypeError):
            invalid[path.stem] = "invalid_record"
    return config, selected, valid, invalid, failures


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    with (args.output_dir / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        _, selected, valid, invalid, data_errors = validate_experiment(args.output_dir)
        result = {"selected_admissions": len(selected), "valid_results": len(valid),
                  "invalid_results": invalid, "data_errors": data_errors,
                  "missing_or_invalid_admissions": len(selected) - len(valid)}
        atomic_json(args.output_dir / "validation_report.json", result)
    print(json.dumps(result, indent=2))
    return 0 if len(valid) == len(selected) and not invalid else 1


if __name__ == "__main__":
    raise SystemExit(main())

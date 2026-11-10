"""Reevaluate saved CLH predictions by patient split at note/admission level."""

import argparse
import csv
import json
import math
import sys
from collections import OrderedDict
from datetime import datetime
from pathlib import Path


METRICS = ["f1_micro", "f1_macro", "recall", "precision", "specificity",
           "accuracy", "prediction-bias-ratio"]


def load_rows(predictions_path, manifest_path):
    predictions = json.loads(predictions_path.read_text())
    with manifest_path.open(newline="") as handle:
        manifest = list(csv.DictReader(handle))
    required = {"aid", "note_id", "hadm_id", "subject_id", "split"}
    if not manifest or not required.issubset(manifest[0]):
        raise ValueError("Manifest is missing required identifier columns")
    lookup = {row["aid"]: row for row in manifest}
    if len(lookup) != len(manifest):
        raise ValueError("Manifest contains duplicate aid values")
    ids = [str(row["aid"]) for row in predictions]
    if len(ids) != len(set(ids)) or set(ids) != set(lookup):
        raise ValueError("Prediction and manifest aid values must match exactly, without duplicates")
    if len(ids) != 560:
        raise ValueError("Expected 560 evaluated notes")
    if {row["split"] for row in manifest} != {"development", "validation", "test"}:
        raise ValueError("Expected development/validation/test patient manifest")
    patient_splits, admission_patients, rows = {}, {}, []
    for prediction in predictions:
        meta = lookup[str(prediction["aid"])]
        hadm, note, patient = (int(meta[k]) for k in ("hadm_id", "note_id", "subject_id"))
        if str(prediction["aid"]) != f"{hadm}_{note}":
            raise ValueError("Manifest identifiers disagree with aid")
        split = meta["split"]
        if patient in patient_splits and patient_splits[patient] != split:
            raise ValueError("A patient occurs in more than one split")
        if hadm in admission_patients and admission_patients[hadm] != patient:
            raise ValueError("An admission maps to different patients")
        patient_splits[patient] = split
        admission_patients[hadm] = patient
        for key in ("output", "targets"):
            codes = prediction[key]
            if not isinstance(codes, list) or any(not isinstance(code, str) for code in codes):
                raise ValueError(f"Expected a list of code strings in {key}")
        rows.append({"aid": str(prediction["aid"]), "hadm_id": hadm,
                     "subject_id": patient, "split": split,
                     "output": prediction["output"], "targets": prediction["targets"]})
    return rows


def admission_rows(rows):
    admissions = {}
    for row in rows:
        hadm = row["hadm_id"]
        if hadm not in admissions:
            admissions[hadm] = {"output": set(), "targets": set()}
        admissions[hadm]["output"].update(row["output"])
        admissions[hadm]["targets"].update(row["targets"])
    return [{key: sorted(codes) for key, codes in row.items()}
            for row in admissions.values()]


def resource_summary(experiment, logs):
    ledger = experiment / "api_usage.jsonl"
    totals = {name: 0 for name in ("prompt_tokens", "completion_tokens", "total_tokens")}
    missing_usage = 0
    requests = 0
    if ledger.is_file():
        for line in ledger.read_text().splitlines():
            if not line.strip():
                continue
            event = json.loads(line)
            usage = event.get("usage")
            requests += 1
            if not usage or any(usage.get(key) is None for key in totals):
                missing_usage += 1
                continue
            for key in totals:
                totals[key] += int(usage[key])
    start, end, elapsed = None, None, None
    if (logs / "start_time.txt").is_file() and (logs / "end_time.txt").is_file():
        start = (logs / "start_time.txt").read_text().strip()
        end = (logs / "end_time.txt").read_text().strip()
        elapsed = (datetime.fromisoformat(end) - datetime.fromisoformat(start)).total_seconds()
        if elapsed < 0:
            raise ValueError("Negative elapsed run time")
    return {
        "scope": "Whole original 560-note pipeline run, across all four agents",
        "usage_ledger": str(ledger),
        "requests_recorded": requests if ledger.is_file() else None,
        "api_tokens_recorded": totals if ledger.is_file() else None,
        "responses_with_missing_usage": missing_usage if ledger.is_file() else None,
        "start_time": start, "end_time": end, "elapsed_seconds": elapsed,
        "previously_reported_elapsed_seconds": 9568,
        "per_split_tokens": None, "per_split_elapsed_time": None,
        "attribution_limit": "Original usage ledger lacks note IDs and request durations. Exact split-level tokens/time cannot be reconstructed from this ledger.",
        "token_limit": "Totals cover recorded API responses, including recorded retries. They do not prove that unrecorded or interrupted requests consumed zero tokens.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--experiment-dir", type=Path, required=True)
    parser.add_argument("--run-log-dir", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.project_root.resolve() / "experiments"))
    import utils as clh_utils
    import torch

    config = json.loads((args.experiment_dir / "config.json").read_text())
    if not config.get("all_codes"):
        raise ValueError("This report expects the completed all_codes=True run")
    rows = load_rows(args.experiment_dir / "assign_responses.json", args.manifest)
    trie = clh_utils.build_icd_trie(year=2022)
    labels = OrderedDict((code, index) for index, code in enumerate(sorted(trie.lookup), start=1))

    def metrics(data):
        monitor = clh_utils.TrieClassificationMonitor(trie=labels)
        monitor.update(target_inputs=[row["targets"] for row in data],
                       pred_inputs=[row["output"] for row in data])
        return {key: value.item() if isinstance(value, torch.Tensor) else value
                for key, value in monitor.get().items()}

    all_note_metrics = metrics(rows)
    reference = json.loads((args.experiment_dir / "assign_overall_metrics.json").read_text())
    differences = {key: {"saved": reference[key], "recalculated": all_note_metrics[key]}
                   for key in METRICS if not math.isclose(
                       reference[key], all_note_metrics[key], rel_tol=1e-5, abs_tol=1e-6)}
    if differences:
        raise ValueError("Whole-cohort metrics did not reproduce: " + json.dumps(differences))
    report = {
        "experiment_dir": str(args.experiment_dir), "manifest": str(args.manifest),
        "evaluation": "Final Assign predictions against full targets; admission union covers evaluated ICD-10-CM notes only",
        "split_status": "Retrospective patient split of the previously evaluated cohort",
        "macro_definition": "CLH macro-F1 excludes labels with no TP, FP or FN within each evaluated subset",
        "whole_cohort_note_metrics_reproduced": True,
        "resources": resource_summary(args.experiment_dir, args.run_log_dir),
        "results": [],
    }
    for split in ("all", "development", "validation", "test"):
        subset = rows if split == "all" else [row for row in rows if row["split"] == split]
        for unit in ("note", "admission"):
            data = subset if unit == "note" else admission_rows(subset)
            result = {"split": split, "evaluation_unit": unit,
                      "patients": len({row["subject_id"] for row in subset}),
                      "admissions": len({row["hadm_id"] for row in subset}),
                      "notes": len(subset), "evaluated_units": len(data)}
            result.update(all_note_metrics if split == "all" and unit == "note" else metrics(data))
            report["results"].append(result)
            print(json.dumps(result))
    args.output_dir.mkdir(parents=True, exist_ok=False)
    (args.output_dir / "split_evaluation.json").write_text(json.dumps(report, indent=2) + "\n")
    with (args.output_dir / "split_metrics.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(report["results"][0]))
        writer.writeheader()
        writer.writerows(report["results"])
    print("Whole-run resources:", json.dumps(report["resources"]))
    print("Saved report:", args.output_dir.resolve())


if __name__ == "__main__":
    main()

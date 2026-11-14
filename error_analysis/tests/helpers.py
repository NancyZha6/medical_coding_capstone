"""Synthetic fixtures for the final evaluated-note run; no patient data."""
import csv
import json

import pytest


@pytest.fixture
def inputs(tmp_path):
    notes = [
        {"note_id": "11", "hadm_id": 101, "subject_id": 1, "text": "Diagnosis: hypertension.", "gold_evidence": "SECRET_GOLD_EVIDENCE"},
        {"note_id": "12", "hadm_id": 101, "subject_id": 1, "text": "No active pneumonia."},
        {"note_id": "13", "hadm_id": 101, "subject_id": 1, "text": "An additional source note."},
        {"note_id": "21", "hadm_id": 102, "subject_id": 2, "text": "Diagnosis: kidney injury."},
        {"note_id": "31", "hadm_id": 103, "subject_id": 3, "text": "Validation note."},
    ]
    manifest = [
        {"aid": "101_11", "note_id": 11, "hadm_id": 101, "subject_id": 1, "split": "development"},
        {"aid": "101_12", "note_id": 12, "hadm_id": 101, "subject_id": 1, "split": "development"},
        {"aid": "102_21", "note_id": 21, "hadm_id": 102, "subject_id": 2, "split": "development"},
        {"aid": "103_31", "note_id": 31, "hadm_id": 103, "subject_id": 3, "split": "validation"},
    ]
    predictions = [{"aid": row["aid"], "output": ["I10"], "targets": ["SECRET_GOLD_CODE"],
                    "evidence_spans": "SECRET_GOLD_SPAN"} for row in manifest]
    (tmp_path / "notes.jsonl").write_text("\n".join(json.dumps(row) for row in notes))
    (tmp_path / "predictions.json").write_text(json.dumps(predictions))
    with (tmp_path / "manifest.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(manifest[0]))
        writer.writeheader()
        writer.writerows(manifest)
    return tmp_path, None


def no_issues(admission):
    return {"admission_id": admission, "review_status": "no_issue_detected", "issues": [],
            "overall_reason": "No actionable issue identified from supplied documentation."}


def issue(admission="101", quote="Diagnosis: hypertension."):
    return {"admission_id": admission, "review_status": "issues_detected", "issues": [{
        "error_type": "E02_UNSUPPORTED_CODE", "affected_codes": ["I10"],
        "clinical_concept": "hypertension", "clinical_evidence": [{"note_id": "11", "quote": quote}],
        "reason": "The supplied note requires further review.", "assessment": "possible_error",
        "recommended_action": "evidence_recheck"}], "overall_reason": "One potential issue."}


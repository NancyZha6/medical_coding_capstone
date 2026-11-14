"""Data allowlists, prompt rendering and deterministic output validation."""

import csv
import hashlib
import json
import os
import string
from collections import defaultdict
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

ERROR_TYPES = [
    "E01_MISSING_DIAGNOSIS", "E02_UNSUPPORTED_CODE", "E03_WRONG_CLINICAL_CONCEPT",
    "E04_ASSERTION_TEMPORAL_ERROR", "E05_WRONG_SPECIFICITY_MODIFIER",
    "E06_GUIDELINE_COMBINATION_ERROR", "E07_SEQUENCING_ERROR", "E08_INVALID_CODE",
]
ASSESSMENTS = ["likely_error", "possible_error", "needs_verification"]
ACTIONS = ["targeted_reextraction", "icd_search", "evidence_recheck", "hierarchy_lookup",
           "guideline_retrieval", "sequencing_check", "code_validation", "manual_review"]
PROMPTS = Path(__file__).resolve().parents[1] / "prompts"


class AnalysisFailure(Exception):
    def __init__(self, kind, message):
        self.kind = kind
        super().__init__(message)


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class Evidence(StrictModel):
    note_id: str | None
    quote: str = Field(min_length=1)


class Issue(StrictModel):
    error_type: Literal[
        "E01_MISSING_DIAGNOSIS", "E02_UNSUPPORTED_CODE", "E03_WRONG_CLINICAL_CONCEPT",
        "E04_ASSERTION_TEMPORAL_ERROR", "E05_WRONG_SPECIFICITY_MODIFIER",
        "E06_GUIDELINE_COMBINATION_ERROR", "E07_SEQUENCING_ERROR", "E08_INVALID_CODE",
    ]
    affected_codes: list[str]
    clinical_concept: str = Field(min_length=1)
    clinical_evidence: list[Evidence]
    reason: str = Field(min_length=1)
    assessment: Literal["likely_error", "possible_error", "needs_verification"]
    recommended_action: Literal[
        "targeted_reextraction", "icd_search", "evidence_recheck", "hierarchy_lookup",
        "guideline_retrieval", "sequencing_check", "code_validation", "manual_review",
    ]


class Analysis(StrictModel):
    admission_id: str
    review_status: Literal["issues_detected", "no_issue_detected", "insufficient_information"]
    issues: list[Issue]
    overall_reason: str = Field(min_length=1)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def write_jsonl(path, rows):
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    temporary.replace(path)


def numeric_id(value):
    try:
        number = Decimal(str(value))
    except InvalidOperation as exc:
        raise AnalysisFailure("data_error", "Identifiers must be positive integers") from exc
    if not number.is_finite() or number != number.to_integral_value() or number <= 0:
        raise AnalysisFailure("data_error", "Identifiers must be positive decimal integers")
    return str(int(number))


def read_notes(path):
    """Read only permitted fields; no annotation/evidence/label columns."""
    aliases = {"ROW_ID": "note_id", "HADM_ID": "hadm_id", "SUBJECT_ID": "subject_id",
               "TEXT": "text", "CATEGORY": "note_type"}
    allowed = {"note_id", "hadm_id", "subject_id", "text", "note_type"}
    if path.suffix == ".parquet":
        import polars as pl
        schema = pl.read_parquet_schema(path)
        columns = [key for key in schema if aliases.get(key, key) in allowed]
        data = pl.read_parquet(path, columns=columns).to_dicts()
    elif path.suffix == ".jsonl":
        with path.open() as handle:
            data = [json.loads(line) for line in handle if line.strip()]
    else:
        raise AnalysisFailure("data_error", "Notes must be MDACE parquet or explicit JSONL note records")
    return [{aliases.get(key, key): value for key, value in row.items()
             if aliases.get(key, key) in allowed} for row in data]


def prepare_cases(settings):
    """Build admission inputs using only the manifest, notes, and predicted output."""
    with Path(settings["manifest"]).open(newline="") as handle:
        manifest = list(csv.DictReader(handle))
    required = {"aid", "note_id", "hadm_id", "subject_id", "split"}
    if not manifest or not required.issubset(manifest[0]):
        raise AnalysisFailure("data_error", "Manifest lacks required identifier fields")
    patients, admissions, seen, manifest_groups = {}, {}, set(), defaultdict(list)
    for row in manifest:
        note, admission, patient = (numeric_id(row[key]) for key in ("note_id", "hadm_id", "subject_id"))
        if row["aid"] != f"{admission}_{note}" or row["aid"] in seen:
            raise AnalysisFailure("data_error", "Manifest has duplicate or inconsistent note identifiers")
        if patient in patients and patients[patient] != row["split"]:
            raise AnalysisFailure("data_error", "Manifest has patient overlap across splits")
        if admission in admissions and admissions[admission] != (patient, row["split"]):
            raise AnalysisFailure("data_error", "Manifest has inconsistent admission membership")
        seen.add(row["aid"])
        patients[patient] = row["split"]
        admissions[admission] = (patient, row["split"])
        manifest_groups[admission].append({"aid": row["aid"], "note_id": note})
    selected = {key for key, (_, split) in admissions.items()
                if settings["split"] == "all" or split == settings["split"]}
    if settings.get("admission_ids"):
        requested = set(settings["admission_ids"])
        if not requested.issubset(selected):
            raise AnalysisFailure("data_error", "An explicit admission ID is outside the selected split")
        selected = requested
    selected = sorted(selected, key=int)
    if settings["limit"]:
        selected = selected[:settings["limit"]]
    if not selected:
        raise AnalysisFailure("data_error", "Selection contains no admissions")

    baseline = {}
    # Gold fields may exist in this file; none are copied into the admission input.
    for row in json.loads(Path(settings["predictions"]).read_text()):
        aid = str(row["aid"])
        if aid in baseline:
            raise AnalysisFailure("data_error", "Baseline predictions contain duplicate aid values")
        baseline[aid] = {"output": row.get("output")}
    note_groups = defaultdict(list)
    for row in read_notes(Path(settings["notes"])):
        try:
            admission = numeric_id(row.get("hadm_id"))
        except AnalysisFailure:
            continue
        if admission in selected:
            note_groups[admission].append(row)
    descriptions = {}
    if settings.get("code_descriptions"):
        descriptions = json.loads(Path(settings["code_descriptions"]).read_text())
        if not isinstance(descriptions, dict) or any(not isinstance(value, str) for value in descriptions.values()):
            raise AnalysisFailure("data_error", "Code descriptions must map code strings to descriptions")

    cases, failures = {}, {}
    for admission in selected:
        try:
            expected = manifest_groups[admission]
            predicted = set()
            for item in expected:
                if item["aid"] not in baseline:
                    raise AnalysisFailure("data_error", "Required baseline note prediction is missing")
                codes = baseline[item["aid"]]["output"]
                if not isinstance(codes, list) or any(not isinstance(code, str) or not code.strip() for code in codes):
                    raise AnalysisFailure("data_error", "Predicted output must be a list of nonempty code strings")
                predicted.update(codes)
            notes = {}
            expected_ids = {row["note_id"] for row in expected}
            for row in note_groups[admission]:
                note_id = numeric_id(row.get("note_id"))
                if settings["note_scope"] == "evaluated" and note_id not in expected_ids:
                    continue
                if row.get("subject_id") is not None and numeric_id(row["subject_id"]) != admissions[admission][0]:
                    raise AnalysisFailure("data_error", "Source patient ID differs from manifest")
                text = row.get("text")
                if not isinstance(text, str) or not text.strip():
                    raise AnalysisFailure("data_error", "A required note has no usable clinical text")
                note = {"note_id": note_id, "note_type": str(row.get("note_type") or ""), "text": text}
                if note_id in notes and notes[note_id] != note:
                    raise AnalysisFailure("data_error", "Source contains conflicting text for a note ID")
                notes[note_id] = note
            if not expected_ids.issubset(notes):
                raise AnalysisFailure("data_error", "Source notes do not cover every evaluated note in the admission")
            cases[admission] = {
                "admission_id": admission,
                "notes": sorted(notes.values(), key=lambda row: int(row["note_id"])),
                "predicted_codes": [{"code": code, **({"description": descriptions[code]} if code in descriptions else {})}
                                    for code in sorted(predicted)],
            }
        except AnalysisFailure as exc:
            failures[admission] = {"kind": exc.kind, "message": str(exc)}
    return selected, cases, failures


def render_messages(case, system, user):
    permitted = {"admission_id", "clinical_notes", "predicted_codes", "clh_report", "icd_reference"}
    for _, field, spec, conversion in string.Formatter().parse(user):
        if field is not None and (field not in permitted or spec or conversion):
            raise AnalysisFailure("prompt_error", "User template has an unsupported placeholder")
    user = user.replace("[OPTIONAL CLH REPORT]\n{clh_report}", "")
    user = user.replace("[OPTIONAL ICD-10-CM REFERENCE]\n{icd_reference}", "")
    content = user.format(
        admission_id=case["admission_id"],
        clinical_notes=json.dumps(case["notes"], ensure_ascii=False),
        predicted_codes=json.dumps({"codes": case["predicted_codes"],
                                    "ordering": "unordered set; no principal diagnosis specified"}, ensure_ascii=False),
        clh_report="Not supplied", icd_reference="Not supplied",
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": content}]


def parse_analysis(content, case):
    if not isinstance(content, str) or not content.strip():
        raise AnalysisFailure("empty_output", "Final answer is empty")
    def unique_object(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("Duplicate JSON key")
            result[key] = value
        return result
    try:
        value = json.loads(content, object_pairs_hook=unique_object)
    except (ValueError, TypeError) as exc:
        raise AnalysisFailure("invalid_json", "Response is not exactly one valid JSON object") from exc
    return validate_analysis(value, case)


def validate_analysis(value, case):
    try:
        result = Analysis.model_validate(value)
    except ValidationError as exc:
        raise AnalysisFailure("schema_validation", "Response does not satisfy the analysis schema") from exc
    if result.admission_id != case["admission_id"]:
        raise AnalysisFailure("schema_validation", "Response admission ID differs from input")
    if bool(result.issues) != (result.review_status == "issues_detected") or not result.overall_reason.strip():
        raise AnalysisFailure("schema_validation", "Review status and issues are inconsistent")
    codes = {row["code"] for row in case["predicted_codes"]}
    notes = {row["note_id"]: row["text"] for row in case["notes"]}
    seen = set()
    for issue in result.issues:
        if not issue.reason.strip() or not issue.clinical_concept.strip():
            raise AnalysisFailure("schema_validation", "Issue reason and concept must be nonempty")
        if not set(issue.affected_codes).issubset(codes):
            raise AnalysisFailure("schema_validation", "Affected code is absent from baseline predictions")
        if issue.error_type == "E07_SEQUENCING_ERROR":
            raise AnalysisFailure("schema_validation", "Input has no code ordering or principal diagnosis")
        if issue.error_type in {"E06_GUIDELINE_COMBINATION_ERROR", "E08_INVALID_CODE"} and issue.assessment != "needs_verification":
            raise AnalysisFailure("schema_validation", "Rule/version-dependent finding requires reference verification")
        signature = (issue.error_type, tuple(sorted(set(issue.affected_codes))), issue.clinical_concept.casefold().strip())
        if signature in seen:
            raise AnalysisFailure("schema_validation", "Duplicate issue type, concept and affected code set")
        seen.add(signature)
        for evidence in issue.clinical_evidence:
            if not evidence.quote.strip():
                raise AnalysisFailure("evidence_validation", "Evidence quotation is empty")
            if evidence.note_id is not None:
                if evidence.note_id not in notes or evidence.quote not in notes[evidence.note_id]:
                    raise AnalysisFailure("evidence_validation", "Quotation is not an exact substring of its input note")
            elif not any(evidence.quote in text for text in notes.values()):
                raise AnalysisFailure("evidence_validation", "Quotation is absent from all input notes")
    return result.model_dump()


def refresh_exports(output):
    records = [json.loads(path.read_text()) for path in sorted((output / "records").glob("*.json"))]
    attempts = [json.loads(path.read_text()) for path in sorted((output / "attempts").glob("*.json"))]
    write_jsonl(output / "predictions.jsonl", records)
    write_jsonl(output / "raw_responses.jsonl", attempts)
    write_jsonl(output / "failures.jsonl", [row for row in attempts if row["status"] != "ok"])
    return records, attempts

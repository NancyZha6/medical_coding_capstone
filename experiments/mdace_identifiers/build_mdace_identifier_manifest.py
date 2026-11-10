"""Recover patient IDs for saved MDACE predictions and export split manifests."""

import argparse
import csv
import itertools
import json
import math
import os
import random
from decimal import Decimal, InvalidOperation
from pathlib import Path

import polars as pl


def identifier(value):
    try:
        number = Decimal(str(value))
    except InvalidOperation as exc:
        raise ValueError("Source contains an invalid identifier") from exc
    if not number.is_finite() or number != number.to_integral_value() or number <= 0:
        raise ValueError("Identifiers must be positive integers")
    return int(number)


def load_patient_mapping(path, needed_admissions, needed_notes):
    if path.suffix.lower() == ".parquet":
        schema = pl.read_parquet_schema(path)
        columns = {name.lower(): name for name in schema}
        needed = ["subject_id", "hadm_id"]
        if "note_id" in columns:
            needed.append("note_id")
        elif "row_id" in columns:
            columns["note_id"] = columns["row_id"]
            needed.append("note_id")
        missing = set(needed) - set(columns)
        if missing:
            raise ValueError(f"Mapping parquet is missing columns: {sorted(missing)}")
        data = pl.read_parquet(path, columns=[columns[name] for name in needed])
        data = data.rename({columns[name]: name for name in needed})
    else:
        # ADMISSIONS contains the admission-to-patient relationship.
        data = pl.read_csv(path, columns=["HADM_ID", "SUBJECT_ID"])
        data = data.rename({"HADM_ID": "hadm_id", "SUBJECT_ID": "subject_id"})

    by_note = {}
    by_admission = {}
    for row in data.iter_rows(named=True):
        if row["hadm_id"] is None:
            continue
        admission = identifier(row["hadm_id"])
        if admission not in needed_admissions:
            continue
        patient = identifier(row["subject_id"])
        if admission in by_admission and by_admission[admission] != patient:
            raise ValueError("One admission maps to multiple patients")
        by_admission[admission] = patient
        if "note_id" in row:
            note = identifier(row["note_id"])
            if note not in needed_notes:
                continue
            pair = (admission, patient)
            if note in by_note and by_note[note] != pair:
                raise ValueError("One note maps to conflicting admission/patient IDs")
            by_note[note] = pair
    return by_admission, by_note, "note_id" in data.columns


def original_membership(project, admissions):
    membership = {}
    for label, filename in (("train", "MDace-ev-train.csv"),
                            ("validation", "MDace-ev-val.csv"),
                            ("test", "MDace-ev-test.csv")):
        path = project / "data/mdace/splits" / filename
        with path.open(newline="", encoding="utf-8-sig") as handle:
            for row in csv.reader(handle):
                if not row or not row[0].strip():
                    continue
                admission = identifier(row[0].strip())
                if admission in membership and membership[admission] != label:
                    raise ValueError("An admission occurs in multiple original splits")
                membership[admission] = label
    if admissions - membership.keys():
        raise ValueError("Some evaluated admissions are absent from the original split files")
    return membership


def patient_membership(patients, seed):
    patients = sorted(patients)
    random.Random(seed).shuffle(patients)
    raw = [len(patients) * proportion for proportion in (0.6, 0.2, 0.2)]
    sizes = [math.floor(size) for size in raw]
    order = sorted(range(3), key=lambda i: (-(raw[i] - sizes[i]), i))
    for index in order[:len(patients) - sum(sizes)]:
        sizes[index] += 1
    membership = {}
    offset = 0
    for label, size in zip(("development", "validation", "test"), sizes):
        for patient in patients[offset:offset + size]:
            membership[patient] = label
        offset += size
    return membership


def summarize(rows):
    labels = sorted({row["split"] for row in rows})
    patient_sets = {label: {row["subject_id"] for row in rows if row["split"] == label}
                    for label in labels}
    counts = {}
    for label in labels:
        subset = [row for row in rows if row["split"] == label]
        counts[label] = {
            "patients": len(patient_sets[label]),
            "admissions": len({row["hadm_id"] for row in subset}),
            "notes": len(subset),
        }
    overlaps = {f"{left}/{right}": len(patient_sets[left] & patient_sets[right])
                for left, right in itertools.combinations(labels, 2)}
    return {"counts": counts, "patient_overlap": overlaps}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--mapping", type=Path,
                        help="mdace_notes.parquet or MIMIC-III ADMISSIONS.csv[.gz]")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--expected-notes", type=int, default=560)
    args = parser.parse_args()
    os.umask(0o077)

    predictions = json.loads(args.predictions.read_text())
    if not isinstance(predictions, list) or len(predictions) != args.expected_notes:
        raise ValueError("Prediction count differs from --expected-notes")
    rows = []
    for prediction in predictions:
        aid = str(prediction["aid"])
        parts = aid.split("_")
        if len(parts) != 2:
            raise ValueError("Expected aid in HADM_ID_note_id format")
        admission, note = map(identifier, parts)
        rows.append({"aid": aid, "note_id": note, "hadm_id": admission})
    if len({row["aid"] for row in rows}) != len(rows):
        raise ValueError("Duplicate aid values in predictions")
    if len({row["note_id"] for row in rows}) != len(rows):
        raise ValueError("Duplicate note IDs in predictions")

    admissions = {row["hadm_id"] for row in rows}
    notes = {row["note_id"] for row in rows}
    candidates = [args.project_root / name for name in (
        "data/mdace/processed/mdace_notes.parquet",
        "data/mimic-iii/raw/ADMISSIONS.csv.gz",
        "data/mimic-iii/raw/ADMISSIONS.csv")]
    mapping = args.mapping or next((p for p in candidates if p.is_file()), None)
    if mapping is None:
        raise FileNotFoundError("Supply --mapping with mdace_notes.parquet or ADMISSIONS.csv.gz")
    by_admission, by_note, note_mapping = load_patient_mapping(mapping, admissions, notes)
    for row in rows:
        admission, note = row["hadm_id"], row["note_id"]
        if note_mapping:
            if note not in by_note or by_note[note][0] != admission:
                raise ValueError("A prediction note is missing or has a mismatched source admission")
            row["subject_id"] = by_note[note][1]
        else:
            if admission not in by_admission:
                raise ValueError("A prediction admission has no patient mapping")
            row["subject_id"] = by_admission[admission]

    original = original_membership(args.project_root, admissions)
    patients = {row["subject_id"] for row in rows}
    proposed = patient_membership(patients, args.seed)
    original_rows = [{**row, "split": original[row["hadm_id"]]} for row in rows]
    proposed_rows = [{**row, "split": proposed[row["subject_id"]]} for row in rows]
    report = {
        "predictions": str(args.predictions.resolve()),
        "patient_mapping": str(mapping.resolve()),
        "seed": args.seed,
        "total": {"notes": len(rows), "admissions": len(admissions), "patients": len(patients)},
        "original": summarize(original_rows),
        "proposed_patient60_20_20": summarize(proposed_rows),
        "proposed_split_status": "Retrospective proposed split. Not evidence of an untouched held-out test set.",
    }
    if any(report["proposed_patient60_20_20"]["patient_overlap"].values()):
        raise ValueError("Patient overlap in proposed split")
    args.output_dir.mkdir(parents=True, exist_ok=False, mode=0o700)
    for filename, data in (("identifier_manifest_original.csv", original_rows),
                           (f"identifier_manifest_patient60_20_20_seed{args.seed}.csv", proposed_rows)):
        with (args.output_dir / filename).open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=["aid", "note_id", "hadm_id", "subject_id", "split"])
            writer.writeheader()
            writer.writerows(sorted(data, key=lambda row: (row["subject_id"], row["hadm_id"], row["note_id"])))
    (args.output_dir / "manifest_summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    print("Manifest directory:", args.output_dir.resolve())


if __name__ == "__main__":
    main()

"""Whitelist runtime inputs. Gold and previous error analyses never enter cases."""
from collections import Counter
import csv
import json
from pathlib import Path

from gold_error_analysis.data import Failure, atomic_json, catalogue, digest, identifier, read_notes


def code_list(value):
    if not isinstance(value, list) or any(not isinstance(c, str) or not c.strip() for c in value):
        raise Failure('input_error', 'Expected nonempty code strings in a list')
    return sorted(set(value))


def manifest_rows(path):
    with Path(path).open(newline='') as handle:
        rows = list(csv.DictReader(handle))
    required = {'aid', 'note_id', 'hadm_id', 'subject_id', 'split'}
    if not rows or not required.issubset(rows[0]):
        raise Failure('input_error', 'Manifest is missing identifier fields')
    seen, patients, admissions = set(), {}, {}
    clean = []
    for raw in rows:
        row = {k: raw[k] for k in required}
        for key in ('note_id', 'hadm_id', 'subject_id'):
            row[key] = identifier(row[key])
        a, n, p, split = (row[k] for k in ('hadm_id', 'note_id', 'subject_id', 'split'))
        if row['aid'] != f'{a}_{n}' or row['aid'] in seen or split not in {'development', 'validation', 'test'}:
            raise Failure('input_error', 'Duplicate/inconsistent manifest membership')
        if patients.get(p, split) != split or admissions.get(a, (p, split)) != (p, split):
            raise Failure('input_error', 'Patient/admission occurs across splits')
        seen.add(row['aid'])
        patients[p], admissions[a] = split, (p, split)
        clean.append(row)
    return sorted(clean, key=lambda r: (int(r['hadm_id']), int(r['note_id'])))


def prediction_projection(path):
    """Only aid/output survive; changing targets cannot change runtime decisions."""
    raw = json.loads(Path(path).read_text())
    if not isinstance(raw, list):
        raise Failure('input_error', 'Baseline predictions must be a JSON list')
    projected = {}
    for row in raw:
        aid = str(row['aid'])
        if aid in projected:
            raise Failure('input_error', 'Duplicate baseline aid')
        projected[aid] = code_list(row['output'])
    return projected


def prepare(settings):
    rows = manifest_rows(settings['manifest'])
    predictions = prediction_projection(settings['predictions'])
    if set(predictions) != {r['aid'] for r in rows}:
        raise Failure('input_error', 'Baseline and full manifest membership must match exactly')
    if settings['expected_baseline_notes'] and len(rows) != settings['expected_baseline_notes']:
        raise Failure('input_error', 'Unexpected baseline cohort size')
    selected = [r for r in rows if r['split'] == settings['split']]
    if settings.get('aids'):
        wanted = set(settings['aids'])
        if len(wanted) != len(settings['aids']) or not wanted.issubset({r['aid'] for r in selected}):
            raise Failure('input_error', 'Selected aids must be unique members of the selected split')
        selected = [r for r in selected if r['aid'] in wanted]
    elif not settings['all_notes']:
        selected = selected[:settings['limit']]
    if not selected:
        raise Failure('input_error', 'No selected notes')
    expected = {(r['hadm_id'], r['note_id']): r for r in selected}
    notes = {}
    for raw in read_notes(Path(settings['notes'])):
        if raw.get('hadm_id') is None or raw.get('note_id') is None:
            continue
        key = identifier(raw['hadm_id']), identifier(raw['note_id'])
        if key not in expected:
            continue
        if raw.get('subject_id') is not None and identifier(raw['subject_id']) != expected[key]['subject_id']:
            raise Failure('input_error', 'Source patient differs from manifest')
        if not isinstance(raw.get('text'), str) or not raw['text'].strip():
            raise Failure('input_error', 'Missing clinical text')
        note = {'note_id': key[1], 'note_type': str(raw.get('note_type') or ''), 'text': raw['text']}
        if key in notes and notes[key] != note:
            raise Failure('input_error', 'Conflicting note text')
        notes[key] = note
    if set(notes) != set(expected):
        raise Failure('input_error', 'An evaluated note is absent from source notes')
    cases = {r['aid']: {**r, 'notes': [notes[(r['hadm_id'], r['note_id'])]],
                        'predicted_codes': predictions[r['aid']]} for r in selected}
    cohort = {'full_baseline_notes': len(rows), 'split': settings['split'],
              'selected_notes': len(cases), 'selected_admissions': len({r['hadm_id'] for r in selected}),
              'selected_patients': len({r['subject_id'] for r in selected}),
              'split_notes': sum(r['split'] == settings['split'] for r in rows),
              'notes_per_split': dict(Counter(r['split'] for r in rows))}
    return cases, cohort

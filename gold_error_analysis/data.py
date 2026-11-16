"""Frozen baseline membership, exact admission unions and source catalogues."""
from collections import defaultdict
import csv
from decimal import Decimal, InvalidOperation
import hashlib
import json
import os
from pathlib import Path


class Failure(Exception):
    def __init__(self, kind, message):
        self.kind = kind
        super().__init__(message)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    with temp.open('w', encoding='utf-8') as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write('\n')
        handle.flush()
        os.fsync(handle.fileno())
    temp.replace(path)


def jsonl(path, values):
    temp = path.with_suffix(path.suffix + '.tmp')
    with temp.open('w', encoding='utf-8') as handle:
        for value in values:
            handle.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + '\n')
    temp.replace(path)


def identifier(value):
    try:
        number = Decimal(str(value))
    except InvalidOperation as exc:
        raise Failure('input_error', 'Invalid identifier') from exc
    if not number.is_finite() or number <= 0 or number != number.to_integral_value():
        raise Failure('input_error', 'Identifiers must be positive integers')
    return str(int(number))


def codes(value):
    if not isinstance(value, list) or any(not isinstance(c, str) or not c.strip() for c in value):
        raise Failure('input_error', 'Codes must be lists of nonempty strings')
    return set(value)  # Preserve the exact baseline strings; no new normalization.


def read_notes(path):
    aliases = {'HADM_ID': 'hadm_id', 'ROW_ID': 'note_id', 'SUBJECT_ID': 'subject_id',
               'TEXT': 'text', 'CATEGORY': 'note_type'}
    allowed = {'hadm_id', 'note_id', 'subject_id', 'text', 'note_type'}
    if path.suffix == '.jsonl':
        rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    elif path.suffix == '.parquet':
        try:
            import pyarrow.parquet as pq
            columns = [c for c in pq.read_schema(path).names if aliases.get(c, c) in allowed]
            rows = pq.read_table(path, columns=columns).to_pylist()
        except ImportError:
            import polars as pl
            columns = [c for c in pl.read_parquet_schema(path) if aliases.get(c, c) in allowed]
            rows = pl.read_parquet(path, columns=columns).to_dicts()
    else:
        raise Failure('input_error', 'Notes must be parquet or JSONL')
    return [{aliases.get(k, k): v for k, v in r.items() if aliases.get(k, k) in allowed} for r in rows]


def prepare(settings):
    with Path(settings['manifest']).open(newline='') as handle:
        manifest = list(csv.DictReader(handle))
    required = {'aid', 'note_id', 'hadm_id', 'subject_id', 'split'}
    if not manifest or not required.issubset(manifest[0]):
        raise Failure('input_error', 'Manifest is missing required fields')
    seen, patients, admissions, members = set(), {}, {}, defaultdict(list)
    for row in manifest:
        a, n, p = (identifier(row[k]) for k in ('hadm_id', 'note_id', 'subject_id'))
        split = row['split']
        if row['aid'] != f'{a}_{n}' or row['aid'] in seen or split not in {'development', 'validation', 'test'}:
            raise Failure('input_error', 'Duplicate/inconsistent note ID or split')
        if p in patients and patients[p] != split:
            raise Failure('input_error', 'Patient occurs in multiple splits')
        if a in admissions and admissions[a] != (p, split):
            raise Failure('input_error', 'Admission membership is inconsistent')
        seen.add(row['aid'])
        patients[p], admissions[a] = split, (p, split)
        if split == 'development':
            members[a].append({'aid': row['aid'], 'note_id': n})
    raw = json.loads(Path(settings['predictions']).read_text())
    lookup = {}
    for row in raw:
        aid = str(row['aid'])
        if aid in lookup:
            raise Failure('input_error', 'Duplicate baseline prediction ID')
        # Gold codes are intentionally used; gold evidence and other fields are not.
        lookup[aid] = {'output': row.get('output'), 'targets': row.get('targets')}
    if set(lookup) != seen or len(seen) != settings['expected_baseline_notes']:
        raise Failure('input_error', 'Baseline and manifest membership do not match exactly')
    expected = {(a, r['note_id']) for a, rows in members.items() for r in rows}
    source = {}
    for row in read_notes(Path(settings['notes'])):
        if row.get('hadm_id') is None or row.get('note_id') is None:
            continue
        a, n = identifier(row['hadm_id']), identifier(row['note_id'])
        if (a, n) not in expected:
            continue  # Never include extra admission notes outside baseline membership.
        if row.get('subject_id') is not None and identifier(row['subject_id']) != admissions[a][0]:
            raise Failure('input_error', 'Patient ID differs from frozen manifest')
        if not isinstance(row.get('text'), str) or not row['text'].strip():
            raise Failure('input_error', 'An evaluated note has no usable text')
        note = {'note_id': n, 'note_type': str(row.get('note_type') or ''), 'text': row['text']}
        if (a, n) in source and source[(a, n)] != note:
            raise Failure('input_error', 'Conflicting source note text')
        source[(a, n)] = note
    if set(source) != expected:
        raise Failure('input_error', 'An evaluated baseline note is missing from source')
    cases = {}
    for a in sorted(members, key=int):
        predicted, gold, provenance = set(), set(), []
        for member in sorted(members[a], key=lambda m: int(m['note_id'])):
            row = lookup[member['aid']]
            pc, gc = codes(row['output']), codes(row['targets'])
            predicted.update(pc)
            gold.update(gc)
            provenance.append({'note_id': member['note_id'], 'predicted_codes': sorted(pc)})
        differences = []
        for kind, values in [('FP', predicted - gold), ('FN', gold - predicted)]:
            for index, code in enumerate(sorted(values), 1):
                differences.append({'difference_id': f'{kind}{index:04d}', 'kind': kind, 'code': code})
        cases[a] = {'admission_id': a, 'subject_id': admissions[a][0],
                    'notes': [source[(a, m['note_id'])] for m in sorted(members[a], key=lambda m: int(m['note_id']))],
                    'predicted_codes': sorted(predicted), 'gold_codes': sorted(gold),
                    'predictions_by_note': provenance, 'differences': differences}
    note_count = sum(len(c['notes']) for c in cases.values())
    if len(cases) != settings['expected_admissions'] or note_count != settings['expected_development_notes']:
        raise Failure('input_error', 'Development cohort size differs from configured expected counts')
    requested = settings.get('admission_ids')
    if requested:
        if len(requested) != len(set(requested)) or not set(requested).issubset(cases):
            raise Failure('input_error', 'Requested admissions must be unique development IDs')
        selected = sorted(requested, key=int)
    else:
        selected = list(cases) if settings['all_development'] else list(cases)[:settings['limit']]
    selected_cases = {a: cases[a] for a in selected}
    cohort = {'development_admissions': len(cases), 'evaluated_notes': note_count,
              'admissions_with_code_difference': sum(bool(c['differences']) for c in cases.values()),
              'admissions_with_exact_code_match': sum(not c['differences'] for c in cases.values()),
              'FP_items': sum(d['kind'] == 'FP' for c in cases.values() for d in c['differences']),
              'FN_items': sum(d['kind'] == 'FN' for c in cases.values() for d in c['differences'])}
    return selected_cases, cohort


def catalogue(case, width=700):
    refs, blocks = {}, []
    for n, note in enumerate(case['notes']):
        blocks.append(f"\nNOTE {n}: note_id={note['note_id']} note_type={note['note_type']}\n")
        start, index, text = 0, 0, note['text']
        while start < len(text):
            end = min(start + width, len(text))
            if end < len(text):
                boundary = text.rfind('\n', start + width // 3, end)
                if boundary < 0:
                    boundary = text.rfind(' ', start + width // 2, end)
                if boundary >= 0:
                    end = boundary + 1
            ref = f'N{n}P{index}'
            refs[ref] = {'note_id': note['note_id'], 'start': start, 'end': end, 'quote': text[start:end]}
            blocks.append(f'\n[{ref}]\n{text[start:end]}')
            start, index = end, index + 1
    return refs, ''.join(blocks)

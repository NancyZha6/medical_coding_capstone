"""Synthetic truncation recovery, provenance, accounting and paired evaluation."""
from copy import deepcopy
import csv
import json
from pathlib import Path
import sys

import httpx
import pytest

import clh_candidate_a_r1_recovery as recovery
from clh_refinement.data import Failure, atomic_json, digest
from clh_refinement_v2a_r1.schema import audit_schema
from clh_refinement_v2a_r1.protocol import validate_audit
from clh_refinement_v2a_r1.run import DEFAULTS, make_config, ROOT
from clh_refinement_v2a_r1.reference import OfficialRetriever
from clh_refinement.client import usage_summary


@pytest.fixture(scope='module')
def reference():
    return OfficialRetriever()


@pytest.fixture
def case():
    return dict(aid='10_100', hadm_id='10', note_id='100', subject_id='1', split='development',
                predicted_codes=['I10'], notes=[dict(note_id='100', note_type='Discharge summary',
                text='Hypertension is documented. Hyperlipidemia is documented.')])


def audit(case):
    return {'coverage': {c: {'status': 'supported', 'evidence_refs': ['N0P0'], 'reason': 'Documented'}
                          for c in case['predicted_codes']},
            'text_review_summary': 'Whole note reviewed both ways', 'issues': []}


def test_bounded_schema_preserves_coverage_enums_and_original_schema(case):
    source = audit_schema(case)
    before = deepcopy(source)
    new = recovery.bounded_schema(source)
    assert source == before
    assert new['properties']['coverage'] == source['properties']['coverage']
    assert new['$defs']['EvidenceIssue']['properties']['clinical_support'] == source['$defs']['EvidenceIssue']['properties']['clinical_support']
    assert new['$defs']['EvidenceIssue']['properties']['evidence_refs']['maxItems'] == 6
    assert new['$defs']['Coverage']['properties']['reason']['maxLength'] == 300
    assert new['$defs']['EvidenceIssue']['properties']['affected_codes']['maxItems'] == 1


@pytest.mark.parametrize('change', ['summary', 'refs', 'reason'])
def test_local_bounds_reject_without_trimming(case, change):
    wire = audit(case)
    if change == 'summary':
        wire['text_review_summary'] = 'x' * 701
    elif change == 'refs':
        wire['coverage']['I10']['evidence_refs'] = ['N0P0'] * 7
    else:
        wire['coverage']['I10']['reason'] = 'x' * 301
    before = deepcopy(wire)
    schema = recovery.bounded_schema(audit_schema(case))
    with pytest.raises(Failure, match='serialization'):
        recovery.check_bounds(wire, schema, schema['$defs'])
    assert wire == before


def test_overlay_does_not_replace_successes_or_change_gold():
    rows = [{'aid': 'a', 'status': 'ok', 'gold': ['I10'], 'refined': ['I10']},
            {'aid': 'b', 'status': 'fallback_after_failure', 'gold': ['E78.5'], 'refined': []}]
    old = deepcopy(rows)
    new = recovery.overlay_rows(rows, {'b': {'status': 'ok', 'final_codes': ['E78.5']}})
    assert rows == old and new[0] == old[0]
    assert new[1]['gold'] == old[1]['gold'] and new[1]['refined'] == ['E78.5']
    with pytest.raises(Failure):
        recovery.overlay_rows(rows, {'a': {'status': 'ok', 'final_codes': []}})
    with pytest.raises(Failure):
        recovery.overlay_rows(rows, {'outside': {'status': 'ok', 'final_codes': []}})


def client_output(tmp_path):
    for folder in ('attempts', 'stages'):
        (tmp_path / folder).mkdir(exist_ok=True)


def make_api(case, seen, finishes):
    def handler(request):
        if request.url.path.endswith('/models'):
            return httpx.Response(200, json={'data': [{'id': DEFAULTS['model'],
                'root': DEFAULTS['expected_model_root'], 'max_model_len': 65536}]})
        if request.url.path.endswith('/tokenize'):
            return httpx.Response(200, json={'count': 1000})
        body = json.loads(request.content)
        seen.append(body)
        finish = finishes[min(len(seen)-1, len(finishes)-1)]
        return httpx.Response(200, json={'choices': [{'finish_reason': finish, 'message': {
            'content': json.dumps(audit(case))}}], 'usage': {'prompt_tokens': 1000,
                'completion_tokens': 10, 'total_tokens': 1010,
                'completion_tokens_details': {'reasoning_tokens': 0}}})
    return handler


def test_client_budgets_accounting_cache_and_no_clinical_input_change(tmp_path, case):
    client_output(tmp_path)
    seen = []
    settings = {**DEFAULTS}
    api = httpx.Client(transport=httpx.MockTransport(make_api(case, seen, ['length', 'stop'])))
    c = recovery.RecoveryClient(tmp_path, settings, 'hash', client=api)
    messages = [{'role': 'user', 'content': case['notes'][0]['text']}]
    validator = lambda content: validate_audit(content, case)
    result = c.call(case['aid'], 'audit', lambda feedback: messages, audit_schema(case), validator)
    assert result['coverage']['I10']['status'] == 'supported'
    assert [r['max_tokens'] for r in seen] == [16384, 30000]
    assert all(r['messages'] == messages and r['chat_template_kwargs'] == {'enable_thinking': False} for r in seen)
    assert settings == DEFAULTS
    assert usage_summary(tmp_path)['recorded_api_tokens_all_attempts']['total_tokens'] == 2020
    c.call(case['aid'], 'audit', lambda feedback: messages, audit_schema(case), validator)
    assert len(seen) == 2  # Resumes a validated stage, no repeated generation.
    c.close()


def test_recovery_does_not_accept_truncated_json_even_if_parseable(tmp_path, case):
    client_output(tmp_path)
    seen = []
    c = recovery.RecoveryClient(tmp_path, dict(DEFAULTS), 'hash', client=httpx.Client(
        transport=httpx.MockTransport(make_api(case, seen, ['length']))))
    with pytest.raises(Failure) as exc:
        c.call(case['aid'], 'audit', lambda f: [], audit_schema(case), lambda s: validate_audit(s, case))
    assert exc.value.kind == 'truncated'
    assert len(seen) == 2 and not list((tmp_path / 'stages').glob('*.json'))
    c.close()


def test_verifier_one_request_limit_still_applies(tmp_path):
    client_output(tmp_path)
    atomic_json(tmp_path / 'attempts' / '10_100_verifier_old.json', {'status': 'response_schema'})
    c = recovery.RecoveryClient(tmp_path, dict(DEFAULTS), 'hash')
    with pytest.raises(Failure) as exc:
        c.call('10_100', 'verifier', lambda f: [], {}, lambda s: s)
    assert exc.value.kind == 'verifier_attempt_exhausted'
    c.close()


@pytest.fixture
def base_run(tmp_path, monkeypatch, case, reference):
    base = tmp_path / 'base'
    base.mkdir()
    (base / '.lock').touch()
    predictions = tmp_path / 'predictions.json'
    atomic_json(predictions, [{'aid': case['aid'], 'output': ['I10'], 'targets': ['I10']}])
    manifest = tmp_path / 'manifest.csv'
    with manifest.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=['aid', 'note_id', 'hadm_id', 'subject_id', 'split'])
        writer.writeheader()
        writer.writerow({k: case[k] for k in writer.fieldnames})
    settings = {**DEFAULTS, 'predictions': str(predictions), 'manifest': str(manifest),
                'notes': str(tmp_path / 'notes.parquet')}
    cases = {case['aid']: case}
    cohort = {'selected_notes': 1, 'selected_admissions': 1, 'selected_patients': 1, 'split': 'development'}
    monkeypatch.setattr(recovery, 'prepare', lambda s: (cases, cohort))
    prompts = {k: (ROOT / 'prompts' / f'{k}.txt').read_text() for k in ('auditor', 'controller', 'verifier')}
    config = make_config(settings, cases, cohort, reference, prompts)
    atomic_json(base / 'config.json', config)
    atomic_json(base / 'runtime_cases.json', cases)
    for k, text in prompts.items():
        (base / f'{k}_prompt.txt').write_text(text)
    record = {'aid': case['aid'], 'status': 'fallback_after_failure', 'error_kind': 'truncated',
              'final_codes': ['I10'], 'config_hash': digest(config), 'input_hash': digest(case)}
    record['record_hash'] = digest(record)
    atomic_json(base / 'records' / f"{case['aid']}.json", record)
    attempt = {'stage': 'audit', 'status': 'truncated', 'inference_sent': True,
               'raw_response': {'choices': [{'finish_reason': 'length', 'message': {'content': '{'}}]},
               'usage': {'prompt_tokens': 100, 'completion_tokens': 30000, 'total_tokens': 30100}}
    atomic_json(base / 'attempts' / f"{case['aid']}_audit_old.json", attempt)
    (base / 'stages').mkdir()
    atomic_json(base / 'sessions' / 'old.json', {'mode': 'inference', 'elapsed_seconds': 300,
                                                'finished_utc': 'done'})
    atomic_json(base / 'summary.json', {'cohort': cohort, 'completed_notes': 0,
                                       'inference_session_seconds_sum': 300})
    return base, cases


def test_gold_changes_cannot_change_runtime_base_projection(base_run, reference):
    base, _ = base_run
    first = recovery.load_base(base, reference)
    p = Path(first[0]['settings']['predictions'])
    data = json.loads(p.read_text())
    data[0]['targets'] = {'malformed_gold': 'not runtime data'}
    atomic_json(p, data)
    second = recovery.load_base(base, reference)
    assert first == second


def test_load_base_refuses_source_or_record_changes(base_run, reference):
    base, _ = base_run
    p = base / 'auditor_prompt.txt'
    p.write_text(p.read_text() + 'modified')
    with pytest.raises(Failure):
        recovery.load_base(base, reference)


def test_end_to_end_mocked_recovery_report_preserves_base(base_run, tmp_path, monkeypatch, case):
    base, _ = base_run
    before = recovery.frozen_files(base)
    output = tmp_path / 'recovery'
    seen = []
    real_client = recovery.RecoveryClient

    def factory(*args, **kwargs):
        return real_client(*args, **kwargs, client=httpx.Client(
            transport=httpx.MockTransport(make_api(case, seen, ['stop']))))

    monkeypatch.setattr(recovery, 'RecoveryClient', factory)

    def invoke(action):
        monkeypatch.setattr(sys, 'argv', ['recovery', action, '--base-dir', str(base), '--output-dir', str(output)])
        return recovery.main()

    assert invoke('prepare') == 0
    assert len(seen) == 0
    assert invoke('preflight') == 0
    assert len(seen) == 0
    assert invoke('run') == 0
    assert len(seen) == 1
    assert invoke('run') == 0
    assert len(seen) == 1
    assert invoke('report') == 0
    assert recovery.frozen_files(base) == before
    d = json.loads((output / 'evaluation' / 'evaluation.json').read_text())
    assert d['complete_inference']
    assert d['resources']['recorded_api_tokens_all_attempts']['total_tokens'] == 31110
    assert d['resources']['base_inference_session_seconds_sum'] == 300
    assert d['resources']['accounting_complete']
    assert all(r['f1_micro'] == 1 for r in d['results'])


def test_failed_recovery_is_not_silently_regenerated(base_run, tmp_path, monkeypatch):
    base, cases = base_run
    output = tmp_path / 'recovery'
    monkeypatch.setattr(sys, 'argv', ['recovery', 'prepare', '--base-dir', str(base), '--output-dir', str(output)])
    assert recovery.main() == 0
    config = json.loads((output / 'config.json').read_text())
    aid, case = next(iter(cases.items()))
    r = {'aid': aid, 'status': 'fallback_after_failure', 'config_hash': digest(config),
         'input_hash': digest(case), 'final_codes': ['I10']}
    r['record_hash'] = digest(r)
    atomic_json(output / 'records' / f'{aid}.json', r)
    monkeypatch.setattr(sys, 'argv', ['recovery', 'run', '--base-dir', str(base), '--output-dir', str(output)])
    with pytest.raises(Failure) as exc:
        recovery.main()
    assert exc.value.kind == 'inspect_recovery_failure'


def test_combined_report_paired_v1_comparison_and_missing_usage(base_run, tmp_path, monkeypatch, reference):
    from clh_refinement import METHOD as V1_METHOD
    base, cases = base_run
    output = tmp_path / 'recovery'
    monkeypatch.setattr(sys, 'argv', ['recovery', 'prepare', '--base-dir', str(base), '--output-dir', str(output)])
    assert recovery.main() == 0
    config = json.loads((output / 'config.json').read_text())
    aid, case = next(iter(cases.items()))
    row = {'aid': aid, 'status': 'ok', 'final_codes': ['I10'],
           'config_hash': digest(config), 'input_hash': digest(case)}
    row['record_hash'] = digest(row)
    atomic_json(output / 'records' / f'{aid}.json', row)
    # A sent request without usage must never produce a zero-cost success exit.
    atomic_json(output / 'attempts' / 'missing.json', {'inference_sent': True, 'status': 'ok',
        'stage': 'audit', 'usage': None})
    previous = tmp_path / 'v1'
    old = deepcopy(json.loads((base / 'config.json').read_text()))
    old['method'] = V1_METHOD
    atomic_json(previous / 'config.json', old)
    atomic_json(previous / 'runtime_cases.json', cases)
    v1_record = {**row, 'config_hash': digest(old), 'final_codes': ['I10', 'E78.5']}
    v1_record.pop('record_hash')
    v1_record['record_hash'] = digest(v1_record)
    atomic_json(previous / 'records' / f'{aid}.json', v1_record)
    monkeypatch.setattr(sys, 'argv', ['recovery', 'report', '--base-dir', str(base),
        '--output-dir', str(output), '--v1-view-dir', str(previous)])
    assert recovery.main() == 1
    report = json.loads((output / 'evaluation/evaluation.json').read_text())
    assert report['complete_inference']
    assert not report['resources']['accounting_complete']
    admission = next(r for r in report['candidate_A_vs_V1'] if r['unit'] == 'admission')
    assert admission['paired_changes']['corrected_FP'] == 1
    assert admission['paired_changes']['deleted_TP'] == 0
    assert admission['metric_differences']['f1_micro'] == pytest.approx(1 / 3)

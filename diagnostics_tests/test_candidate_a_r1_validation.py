"""Synthetic/mocked validation protocol tests; no live inference or test patients."""
from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys

import httpx
import pytest

import run_clh_candidate_a_r1_validation_20261125 as driver
from clh_candidate_a_r1_validation_evaluate import evaluate
from clh_refinement.data import Failure, atomic_json, digest
from clh_refinement.client import usage_summary
from clh_refinement import METHOD as V1_METHOD
from clh_refinement_v2a_r1.run import DEFAULTS, make_config, ROOT
from clh_refinement_v2a_r1.reference import OfficialRetriever


@pytest.fixture(scope='module')
def ref():
    return OfficialRetriever()


@pytest.fixture
def case():
    return dict(aid='10_100', note_id='100', hadm_id='10', subject_id='1', split='validation',
        predicted_codes=['I10'], notes=[dict(note_id='100', note_type='Discharge summary',
        text='Hypertension is documented. No current asthma.')])


def wire(case):
    return {'coverage': {c: dict(status='supported', evidence_refs=['N0P0'], reason='Documented')
                         for c in case['predicted_codes']},
            'text_review_summary': 'Reviewed the whole note both directions', 'issues': []}


def state(tmp_path, case, ref):
    settings = {**DEFAULTS, 'split': 'validation', 'all_notes': True,
        'predictions': str(tmp_path / 'inputs/predictions.json'), 'manifest': str(tmp_path / 'inputs/manifest.csv'),
        'notes': str(tmp_path / 'inputs/notes.parquet')}
    cases = {case['aid']: case}
    cohort = dict(split='validation', selected_notes=1, selected_admissions=1, selected_patients=1)
    prompts = {k: (ROOT / 'prompts' / f'{k}.txt').read_text() for k in ('auditor', 'controller', 'verifier')}
    config = make_config(settings, cases, cohort, ref, prompts)
    config['method'] = driver.METHOD
    config['validation_policy'] = {'base': 'Synthetic R1 fixture', 'recovery_trigger': 'Confirmed audit truncation only'}
    folder = tmp_path / 'base'
    driver.save_config(folder, config, cases, prompts)
    return folder, config, cases, prompts


def api(case, seen, finishes=('stop',), counter=None):
    def handler(request):
        if request.url.path.endswith('/models'):
            return httpx.Response(200, json={'data': [{'id': DEFAULTS['model'],
                'root': DEFAULTS['expected_model_root'], 'max_model_len': 65536}]})
        if request.url.path.endswith('/tokenize'):
            return httpx.Response(200, json={'count': 1000})
        body = json.loads(request.content)
        seen.append(body)
        finish = finishes[min(len(seen) - 1, len(finishes) - 1)]
        return httpx.Response(200, json={'choices': [{'finish_reason': finish,
            'message': {'content': json.dumps(wire(case))}}], 'usage': {'prompt_tokens': 1000,
                'completion_tokens': 10, 'total_tokens': 1010,
                'completion_tokens_details': {'reasoning_tokens': 0}}})
    return handler


def mock_clients(monkeypatch, case, base_seen, recovery_seen, base_finishes=('stop',), recovery_finishes=('stop',)):
    base_cls, recovery_cls = driver.ModelClient, driver.RecoveryClient
    monkeypatch.setattr(driver, 'ModelClient', lambda *a, **kw: base_cls(*a, **kw,
        client=httpx.Client(transport=httpx.MockTransport(api(case, base_seen, base_finishes)))))
    monkeypatch.setattr(driver, 'RecoveryClient', lambda *a, **kw: recovery_cls(*a, **kw,
        client=httpx.Client(transport=httpx.MockTransport(api(case, recovery_seen, recovery_finishes)))))


def test_release_sources_are_frozen():
    assert driver.verify_release()['method'] == driver.METHOD


@pytest.mark.parametrize('argument', ['--split', '--aids', '--max-output-tokens'])
def test_cli_does_not_offer_test_subset_or_tuned_budgets(argument):
    result = subprocess.run([sys.executable, str(Path(driver.__file__)), 'prepare',
        '--output-dir', '/unused', argument, 'test'], capture_output=True, text=True)
    assert result.returncode == 2 and 'unrecognized arguments' in result.stderr


@pytest.mark.parametrize('split', ['development', 'test'])
def test_scope_guard_rejects_other_splits(case, split):
    case['split'] = split
    with pytest.raises(Failure) as exc:
        driver.check_cohort({case['aid']: case}, dict(split=split))
    assert exc.value.kind == 'split_guard'


def test_scope_guard_rejects_validation_subset(case):
    with pytest.raises(Failure):
        driver.check_cohort({case['aid']: case}, dict(split='validation'))


def test_offline_config_has_no_gold_and_input_source_changes_are_rejected(tmp_path, case, ref):
    base, config, cases, prompts = state(tmp_path, case, ref)
    assert config['gold_in_runtime'] is False
    assert 'targets' not in json.dumps(cases)
    changed = deepcopy(config)
    changed['generation']['temperature'] = 0.1
    with pytest.raises(Failure):
        driver.save_config(base, changed, cases, prompts)


def test_preflight_has_no_generation_then_resume_preserves_usage_and_time(tmp_path, monkeypatch, case, ref):
    base, config, cases, prompts = state(tmp_path, case, ref)
    seen, recovery_seen = [], []
    mock_clients(monkeypatch, case, seen, recovery_seen)
    driver.phase(base, config, cases, prompts, ref, preflight=True)
    assert seen == []
    driver.phase(base, config, cases, prompts, ref)
    first, final = driver.combined(tmp_path, config, cases)
    assert first['completed_notes'] == 1 and first['failed_or_incomplete'] == 0
    assert first['recorded_api_tokens_all_attempts']['total_tokens'] == 1010
    sessions = list((base / 'sessions').glob('*.json'))
    driver.phase(base, config, cases, prompts, ref, preflight=True)
    driver.phase(base, config, cases, prompts, ref)
    second, _ = driver.combined(tmp_path, config, cases)
    assert first == second and len(seen) == 1 and recovery_seen == []
    assert sessions == list((base / 'sessions').glob('*.json'))
    assert seen[0]['messages'] and case['notes'][0]['text'] in json.dumps(seen[0]['messages'])
    assert seen[0]['chat_template_kwargs'] == {'enable_thinking': False}
    assert final[case['aid']]['final_codes'] == ['I10']


def test_only_confirmed_auditor_truncation_enters_recovery(tmp_path, monkeypatch, case, ref):
    base, config, cases, prompts = state(tmp_path, case, ref)
    seen, recovery_seen = [], []
    mock_clients(monkeypatch, case, seen, recovery_seen, ('length',))
    driver.phase(base, config, cases, prompts, ref)
    original = driver.records(base, config, cases)
    assert driver.recoverable(base, case['aid'], original[case['aid']])
    assert [r['max_tokens'] for r in seen] == [4096, 8192, 16384, 30000]
    assert original[case['aid']]['status'] == 'fallback_after_failure'
    base_hashes = {p: p.read_bytes() for p in (base / 'records').glob('*.json')}
    rc = {**config, 'method': driver.METHOD + '_recovery', 'base_config_hash': digest(config)}
    rp = {**prompts, 'auditor': prompts['auditor'] + driver.CONCISE}
    rc['prompt_hash'] = digest(rp)
    recovery = tmp_path / 'recovery'
    driver.save_config(recovery, rc, cases, rp)
    driver.phase(recovery, rc, cases, rp, ref, recovery=True)
    summary, final = driver.combined(tmp_path, config, cases)
    assert summary['completed_notes'] == 1 and summary['recovered_notes'] == 1
    assert summary['recorded_api_tokens_all_attempts']['total_tokens'] == 5050
    assert summary['accounting_complete'] and summary['components']['base']['sent_attempts'] == 4
    assert recovery_seen[0]['max_tokens'] == 16384
    assert 'maxLength' in json.dumps(recovery_seen[0]['structured_outputs'])
    assert all(p.read_bytes() == data for p, data in base_hashes.items())
    assert final[case['aid']]['config_hash'] == digest(rc)


@pytest.mark.parametrize('stage,status,finish', [
    ('controller', 'truncated', 'length'), ('audit', 'response_schema', 'stop'),
    ('audit', 'transport_error', None), ('verifier', 'truncated', 'length')])
def test_other_failures_cannot_use_truncation_recovery(tmp_path, stage, status, finish):
    atomic_json(tmp_path / 'attempts/a_audit_x.json', {'stage': stage, 'status': status,
        'raw_response': {'choices': [{'finish_reason': finish}]}})
    assert not driver.recoverable(tmp_path, 'a', {'error_kind': 'truncated'})


def test_failed_recovery_not_regenerated_and_missing_usage_not_zero(tmp_path, monkeypatch, case, ref):
    base, config, cases, prompts = state(tmp_path, case, ref)
    seen, rs = [], []
    mock_clients(monkeypatch, case, seen, rs, ('length',), ('length',))
    driver.phase(base, config, cases, prompts, ref)
    rc = {**config, 'method': driver.METHOD + '_recovery', 'base_config_hash': digest(config)}
    recovery = tmp_path / 'recovery'
    driver.save_config(recovery, rc, cases, prompts)
    with pytest.raises(Failure):
        driver.phase(recovery, rc, cases, prompts, ref, recovery=True)
    assert len(rs) == 2
    with pytest.raises(Failure) as exc:
        driver.phase(recovery, rc, cases, prompts, ref, recovery=True)
    assert exc.value.kind == 'inspect_recovery_failure' and len(rs) == 2
    atomic_json(recovery / 'attempts/missing.json', {'status': 'ok', 'inference_sent': True,
        'stage': 'audit', 'usage': None})
    summary, _ = driver.combined(tmp_path, config, cases)
    assert not summary['accounting_complete']
    assert summary['failed_or_incomplete'] == 1
    prediction = json.loads((tmp_path / 'predictions.json').read_text())[0]
    assert prediction['fallback_to_baseline'] and prediction['output'] == ['I10']


def v1_view(tmp_path, config, cases, ref):
    view = tmp_path / 'v1'
    old = {**config, 'method': V1_METHOD}
    atomic_json(view / 'config.json', old)
    atomic_json(view / 'runtime_cases.json', cases)
    for aid, case in cases.items():
        r = {'status': 'ok', 'final_codes': ['I10', 'E78.5'], 'config_hash': digest(old),
             'input_hash': digest(case)}
        r['record_hash'] = digest(r)
        atomic_json(view / 'records' / f'{aid}.json', r)
    return view


def test_matched_note_and_admission_evaluation_against_v1(tmp_path, monkeypatch, case, ref):
    import csv
    base, config, cases, prompts = state(tmp_path, case, ref)
    settings = config['settings']
    atomic_json(Path(settings['predictions']), [{'aid': case['aid'], 'output': ['I10'], 'targets': ['I10']}])
    with Path(settings['manifest']).open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['aid', 'note_id', 'hadm_id', 'subject_id', 'split'])
        writer.writeheader()
        writer.writerow({k: case[k] for k in writer.fieldnames})
    seen = []
    mock_clients(monkeypatch, case, seen, [])
    driver.phase(base, config, cases, prompts, ref)
    summary, final = driver.combined(tmp_path, config, cases)
    view = v1_view(tmp_path, config, cases, ref)
    driver.check_v1_inputs(view, cases, ref)
    report = evaluate(tmp_path, config, cases, final, summary, view, tmp_path / 'evaluation')
    assert report['complete_inference'] and report['partial_admissions'] == 0
    assert len(report['results']) == 8
    paired = next(r for r in report['candidate_A_vs_V1'] if r['unit'] == 'admission')
    assert paired['paired_changes']['corrected_FP'] == 1
    assert paired['metric_differences']['f1_micro'] == pytest.approx(1/3)
    evaluate(tmp_path, config, cases, final, summary, view, tmp_path / 'evaluation')
    assert len(seen) == 1
    wrong = deepcopy(cases)
    wrong[case['aid']]['notes'][0]['text'] += 'CHANGED'
    with pytest.raises(Failure):
        driver.check_v1_inputs(view, wrong, ref)


def test_evaluation_checks_gold_scope_and_never_reuses_development_v1(tmp_path, case, ref):
    _, config, cases, _ = state(tmp_path, case, ref)
    view = v1_view(tmp_path, config, cases, ref)
    old = json.loads((view / 'config.json').read_text())
    old['settings']['split'] = 'development'
    atomic_json(view / 'config.json', old)
    with pytest.raises(Failure) as exc:
        driver.check_v1_inputs(view, cases, ref)
    assert exc.value.kind == 'comparison_scope'


def test_real_input_preparation_is_gold_blind_and_excludes_extra_admission_note(tmp_path, monkeypatch):
    import argparse
    import csv
    root = tmp_path / 'inputs'
    root.mkdir()
    predictions, manifest, notes = (root / name for name in ('predictions.json', 'manifest.csv', 'notes.jsonl'))
    atomic_json(predictions, [{'aid': '10_100', 'output': ['I10'], 'targets': ['I10']}])
    with manifest.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=['aid', 'hadm_id', 'note_id', 'subject_id', 'split'])
        writer.writeheader()
        writer.writerow(dict(aid='10_100', hadm_id='10', note_id='100', subject_id='1', split='validation'))
    notes.write_text('\n'.join(json.dumps(row) for row in [
        dict(hadm_id='10', note_id='100', note_type='Discharge summary', text='Hypertension is documented.'),
        dict(hadm_id='10', note_id='101', text='EXTRA_ADMISSION_NOTE_MUST_NOT_ENTER')]) + '\n')
    monkeypatch.setattr(driver, 'EXPECTED', (1, 1, 1))
    monkeypatch.setattr(driver, 'DEFAULTS', {**DEFAULTS, 'expected_baseline_notes': 1})
    monkeypatch.setattr(driver, 'MANIFEST_SHA256', driver.sha(manifest))
    monkeypatch.setattr(driver, 'BASELINE_PROJECTION_HASH', digest(driver.prediction_projection(predictions)))
    args = argparse.Namespace(predictions=predictions, manifest=manifest, notes=notes)
    config, cases, prompts, _ = driver.prepare_validation(args)
    atomic_json(predictions, [{'aid': '10_100', 'output': ['I10'], 'targets': {'MALFORMED_GOLD': True}}])
    second, again, next_prompts, _ = driver.prepare_validation(args)
    assert config == second and cases == again and prompts == next_prompts
    assert 'EXTRA_ADMISSION_NOTE' not in json.dumps(cases)
    assert 'MALFORMED_GOLD' not in json.dumps(config) + json.dumps(cases) + json.dumps(prompts)


def test_orchestrator_runs_once_then_reports_without_duplicate_requests(tmp_path, monkeypatch, case, ref):
    import csv
    source = tmp_path / 'fixture'
    source.mkdir()
    _, config, cases, prompts = state(source, case, ref)
    atomic_json(Path(config['settings']['predictions']), [{'aid': case['aid'], 'output': ['I10'], 'targets': ['I10']}])
    with Path(config['settings']['manifest']).open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['aid', 'note_id', 'hadm_id', 'subject_id', 'split'])
        writer.writeheader()
        writer.writerow({k: case[k] for k in writer.fieldnames})
    view = v1_view(source, config, cases, ref)
    monkeypatch.setattr(driver, 'prepare_validation', lambda args: (config, cases, prompts, ref))
    import clh_candidate_a_r1_validation_evaluate as evaluation
    monkeypatch.setattr(evaluation, 'clh_metrics_function', lambda root: lambda rows, field:
        __import__('clh_refinement.evaluate', fromlist=['metrics']).metrics(rows, field))
    seen, recovery_seen = [], []
    mock_clients(monkeypatch, case, seen, recovery_seen)
    output = tmp_path / 'validation'

    def invoke(action):
        monkeypatch.setattr(sys, 'argv', ['driver', action, '--output-dir', str(output), '--v1-view-dir', str(view)])
        return driver.main()

    assert invoke('prepare') == 0 and not seen
    assert invoke('run') == 0 and len(seen) == 1
    first = json.loads((output / 'validation_summary.json').read_text())
    assert first['completed_notes'] == 1 and first['four_metrics_match_original_clh']
    assert invoke('run') == 0 and len(seen) == 1
    assert json.loads((output / 'validation_summary.json').read_text()) == first
    assert invoke('report') == 0 and len(seen) == 1

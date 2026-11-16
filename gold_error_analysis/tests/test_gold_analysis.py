"""Synthetic tests; no real patient inputs and no GPU/API network requests."""
import copy
import csv
import json
from pathlib import Path
import sys

import httpx
import pytest

from gold_error_analysis import data, protocol, report, run


@pytest.fixture
def source(tmp_path):
    notes = [
        {'hadm_id': 101, 'note_id': 11, 'subject_id': 1, 'text': 'The more specific diagnosis is documented.\nExact spacing.  End.', 'note_type': 'test', 'gold_evidence': 'SECRET_GOLD_SPAN'},
        {'hadm_id': 101, 'note_id': 12, 'subject_id': 1, 'text': 'Another evaluated note.'},
        {'hadm_id': 101, 'note_id': 13, 'subject_id': 1, 'text': 'EXTRA_SHOULD_NOT_APPEAR'},
        {'hadm_id': 102, 'note_id': 21, 'subject_id': 2, 'text': 'Exact-match admission.'},
        {'hadm_id': 103, 'note_id': 31, 'subject_id': 3, 'text': 'HELDOUT_SHOULD_NOT_APPEAR'},
    ]
    manifest = [
        {'aid': '101_11', 'hadm_id': 101, 'note_id': 11, 'subject_id': 1, 'split': 'development'},
        {'aid': '101_12', 'hadm_id': 101, 'note_id': 12, 'subject_id': 1, 'split': 'development'},
        {'aid': '102_21', 'hadm_id': 102, 'note_id': 21, 'subject_id': 2, 'split': 'development'},
        {'aid': '103_31', 'hadm_id': 103, 'note_id': 31, 'subject_id': 3, 'split': 'test'},
    ]
    predictions = [
        {'aid': '101_11', 'output': ['I10'], 'targets': ['I11.9'], 'evidence_spans': 'SECRET_GOLD_SPAN'},
        {'aid': '101_12', 'output': ['Z87.891', 'Z87.891'], 'targets': ['Z87.891']},
        {'aid': '102_21', 'output': ['E11.9'], 'targets': ['E11.9']},
        {'aid': '103_31', 'output': ['TEST_P'], 'targets': ['TEST_G']},
    ]
    (tmp_path / 'notes.jsonl').write_text('\n'.join(json.dumps(r) for r in notes))
    (tmp_path / 'predictions.json').write_text(json.dumps(predictions))
    with (tmp_path / 'manifest.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(manifest[0]))
        writer.writeheader()
        writer.writerows(manifest)
    argv = ['gold', '--predictions', str(tmp_path / 'predictions.json'), '--notes', str(tmp_path / 'notes.jsonl'),
            '--manifest', str(tmp_path / 'manifest.csv'), '--output-dir', str(tmp_path / 'out'),
            '--all-development', '--expected-model-root', 'synthetic', '--expected-baseline-notes', '4',
            '--expected-admissions', '2', '--expected-development-notes', '3']
    return tmp_path, argv


def invoke(monkeypatch, source, *extra):
    _, argv = source
    monkeypatch.setattr(sys, 'argv', argv + list(extra))
    return run.main()


def setup_case(monkeypatch, source):
    _, argv = source
    monkeypatch.setattr(sys, 'argv', argv)
    config, cases, cohort, system, user = run.configuration(run.arguments())
    return cases['101'], cohort, system, user


def answer(admission='101'):
    return {'admission_id': admission, 'issues': [{
        'difference_ids': ['FP0001', 'FN0001'], 'error_type': 'E05_WRONG_SPECIFICITY_MODIFIER',
        'clinical_concept': 'Synthetic specificity difference', 'is_replacement': True,
        'evidence_refs': ['N0P0'], 'rule_refs': [], 'assessment': 'supported',
        'reference_status': 'consistent_with_available_notes', 'reason': 'The source documents the specific concept.'}],
        'overall_reason': 'One replacement explains two benchmark difference items.'}


def server(monkeypatch, behavior=None, context=65536, count=150):
    calls = []
    original = httpx.Client
    def handler(request):
        if request.url.path.endswith('/models'):
            return httpx.Response(200, json={'data': [{'id': 'qwen38-27b', 'root': 'synthetic', 'max_model_len': context}]})
        if request.url.path.endswith('/metrics'):
            return httpx.Response(200, text='synthetic 1\n')
        payload = json.loads(request.content)
        encoded = json.dumps(payload)
        assert ('I11.9' in encoded or 'E11.9' in encoded) and '[Ground-truth]' in encoded
        assert 'SECRET_GOLD_SPAN' not in encoded
        assert 'EXTRA_SHOULD_NOT_APPEAR' not in encoded
        assert 'HELDOUT_SHOULD_NOT_APPEAR' not in encoded and 'TEST_G' not in encoded
        assert payload['chat_template_kwargs'] == {'enable_thinking': False}
        if request.url.path == '/tokenize':
            return httpx.Response(200, json={'count': count})
        calls.append(payload)
        if behavior:
            override = behavior(payload, len(calls))
            if override is not None:
                return override
        return httpx.Response(200, json={'choices': [{'finish_reason': 'stop', 'message': {'content': json.dumps(answer())}}],
            'usage': {'prompt_tokens': count, 'completion_tokens': 200, 'total_tokens': count + 200}})
    monkeypatch.setattr(run.httpx, 'Client', lambda **kw: original(transport=httpx.MockTransport(handler), **kw))
    monkeypatch.setattr(run.time, 'sleep', lambda _: None)
    return calls


def test_scope_gold_prompt_and_exact_unions(source, monkeypatch):
    case, cohort, system, user = setup_case(monkeypatch, source)
    assert cohort == {'development_admissions': 2, 'evaluated_notes': 3, 'admissions_with_code_difference': 1,
                      'admissions_with_exact_code_match': 1, 'FP_items': 1, 'FN_items': 1}
    assert case['predicted_codes'] == ['I10', 'Z87.891']
    assert case['gold_codes'] == ['I11.9', 'Z87.891']
    assert [n['note_id'] for n in case['notes']] == ['11', '12']
    message = run.messages(case, system, user)[1]['content']
    assert '[Ground-truth]' in message and 'I11.9' in message
    assert 'SECRET_GOLD_SPAN' not in message
    assert case['differences'][1] == {'difference_id': 'FN0001', 'kind': 'FN', 'code': 'I11.9'}


def test_replacement_covers_two_items_once_and_preserves_source(source, monkeypatch):
    case, _, _, _ = setup_case(monkeypatch, source)
    analysis, _ = protocol.validate_content(json.dumps(answer()), case)
    assert len(analysis['issues']) == 1
    assert len(analysis['issues'][0]['difference_items']) == 2
    assert analysis['issues'][0]['gold_codes'] == ['I11.9']
    assert analysis['issues'][0]['predicted_codes'] == ['I10']
    assert analysis['issues'][0]['evidence'][0]['quote'] == case['notes'][0]['text']
    schema = protocol.schema(case)
    branch = schema['properties']['issues']['items']['anyOf'][0]
    assert branch['properties']['difference_ids']['items']['enum'] == ['FP0001', 'FN0001']
    assert branch['properties']['evidence_refs']['items']['enum'] == ['N0P0', 'N1P0']
    wire_types = protocol.Issue.model_json_schema()['properties']['error_type']['enum']
    request_types = {t for b in schema['properties']['issues']['items']['anyOf']
                     for t in b['properties']['error_type']['enum']}
    assert set(wire_types) == request_types == set(protocol.ERROR_TYPES[:-1] + ['UNCLASSIFIED'])


@pytest.mark.parametrize('change', ['omit', 'repeat', 'unknown_diff', 'unknown_ref', 'bad_replacement',
                                   'e01_fp', 'e02_fn', 'unknown_type', 'e06_no_rule', 'no_evidence', 'unknown_supported'])
def test_invalid_coverage_taxonomy_and_evidence_rejected(source, monkeypatch, change):
    case, _, _, _ = setup_case(monkeypatch, source)
    value = answer()
    issue = value['issues'][0]
    if change == 'omit': issue['difference_ids'] = ['FP0001']; issue['is_replacement'] = False
    elif change == 'repeat': value['issues'].append(copy.deepcopy(issue))
    elif change == 'unknown_diff': issue['difference_ids'] = ['FP9999']
    elif change == 'unknown_ref': issue['evidence_refs'] = ['N0P9999']
    elif change == 'bad_replacement': issue['difference_ids'] = ['FN0001']
    elif change == 'e01_fp': issue['error_type'] = 'E01_MISSING_DIAGNOSIS'
    elif change == 'e02_fn': issue['error_type'] = 'E02_UNSUPPORTED_CODE'
    elif change == 'unknown_type': issue['error_type'] = 'NOT_A_SUPPORTED_TYPE'
    elif change == 'e06_no_rule': issue['error_type'] = 'E06_GUIDELINE_COMBINATION_ERROR'
    elif change == 'no_evidence': issue['evidence_refs'] = []
    elif change == 'unknown_supported': issue['error_type'] = 'UNCLASSIFIED'
    with pytest.raises(data.Failure):
        protocol.validate_content(json.dumps(value), case)


def test_unclassified_is_complete_but_not_a_confirmed_type(source, monkeypatch):
    value = answer()
    value['issues'][0].update(error_type='UNCLASSIFIED', assessment='insufficient_evidence',
                              reference_status='possible_reference_issue', evidence_refs=[], is_replacement=False,
                              reason='Available notes cannot establish the reference diagnosis or a causal explanation.')
    calls = server(monkeypatch, lambda p, n: httpx.Response(200, json={
        'choices': [{'finish_reason': 'stop', 'message': {'content': json.dumps(value)}}],
        'usage': {'prompt_tokens': 150, 'completion_tokens': 200, 'total_tokens': 350}}))
    assert invoke(monkeypatch, source) == 0 and len(calls) == 1
    summary = json.loads((source[0] / 'out/summary.json').read_text())
    assert summary['completed_admissions'] == 2
    assert summary['unclassified_difference_items'] == 2
    assert summary['classification_status_counts']['unclassified'] == 1


def test_full_checkpoint_report_and_costs(source, monkeypatch):
    calls = server(monkeypatch)
    assert invoke(monkeypatch, source, '--dry-run') == 0 and not calls
    assert invoke(monkeypatch, source, '--preflight-only') == 0 and not calls
    assert invoke(monkeypatch, source) == 0 and len(calls) == 1
    out = source[0] / 'out'
    summary = json.loads((out / 'summary.json').read_text())
    assert summary['completed_admissions'] == 2
    assert summary['model_analyzed_admissions'] == 1
    assert summary['deterministic_NA_admissions'] == 1
    assert summary['total_explanation_groups'] == 1
    assert protocol.ERROR_TYPES == [
        'E01_MISSING_DIAGNOSIS', 'E02_UNSUPPORTED_CODE', 'E03_WRONG_CLINICAL_CONCEPT',
        'E04_ASSERTION_TEMPORAL_ERROR', 'E05_WRONG_SPECIFICITY_MODIFIER',
        'E06_GUIDELINE_COMBINATION_ERROR', 'E07_INVALID_CODE']
    assert [r['error_type'] for r in summary['taxonomy_counts']] == protocol.ERROR_TYPES + ['UNCLASSIFIED']
    assert summary['covered_difference_items'] == 2
    assert summary['tokens_this_experiment_all_attempts']['total_tokens'] == 350
    assert invoke(monkeypatch, source) == 0 and len(calls) == 1
    monkeypatch.setattr(sys, 'argv', ['gold', '--output-dir', str(out), '--report-only'])
    assert run.main() == 0 and len(calls) == 1
    record = json.loads((out / 'records/101.json').read_text())
    record['analysis']['issues'][0]['reason'] = 'Changed after generation'
    (out / 'records/101.json').write_text(json.dumps(record))
    assert run.main() == 1


def test_truncation_grows_budget_and_keeps_failed_usage(source, monkeypatch):
    def first_length(payload, n):
        if n == 1:
            return httpx.Response(200, json={'choices': [{'finish_reason': 'length', 'message': {'content': '{'}}],
                'usage': {'prompt_tokens': 150, 'completion_tokens': 8192, 'total_tokens': 8342}})
    calls = server(monkeypatch, first_length)
    assert invoke(monkeypatch, source) == 0
    assert [c['max_tokens'] for c in calls] == [8192, 16384]
    summary = json.loads((source[0] / 'out/summary.json').read_text())
    assert summary['tokens_this_experiment_all_attempts']['total_tokens'] == 8342 + 350


def test_read_timeout_is_not_blindly_retried(source, monkeypatch):
    def timeout(payload, n):
        raise httpx.ReadTimeout('synthetic')
    calls = server(monkeypatch, timeout)
    assert invoke(monkeypatch, source) == 1 and len(calls) == 1
    summary = json.loads((source[0] / 'out/summary.json').read_text())
    assert summary['sent_attempts_without_usage'] == 1
    assert summary['completed_admissions'] == 1


def test_retry_only_missing_and_validation_does_not_increase_budget(source, monkeypatch):
    enabled = {'fail': True}
    def behavior(payload, n):
        if enabled['fail']:
            value = answer()
            value['issues'][0]['evidence_refs'] = ['N99P99']
            return httpx.Response(200, json={'choices': [{'finish_reason': 'stop', 'message': {'content': json.dumps(value)}}],
                'usage': {'prompt_tokens': 150, 'completion_tokens': 200, 'total_tokens': 350}})
    calls = server(monkeypatch, behavior)
    assert invoke(monkeypatch, source) == 1 and len(calls) == 3
    assert invoke(monkeypatch, source) == 1 and len(calls) == 3
    assert all(p['max_tokens'] == 8192 for p in calls)
    enabled['fail'] = False
    assert invoke(monkeypatch, source, '--retry-failed') == 0 and len(calls) == 4
    assert json.loads((source[0] / 'out/summary.json').read_text())['tokens_this_experiment_all_attempts']['total_tokens'] == 1400


def test_input_change_rejects_resume(source, monkeypatch):
    server(monkeypatch)
    assert invoke(monkeypatch, source, '--dry-run') == 0
    path = source[0] / 'predictions.json'
    values = json.loads(path.read_text())
    values[0]['targets'] = ['NEW_GOLD']
    path.write_text(json.dumps(values))
    with pytest.raises(data.Failure, match='Inputs, selection, prompts or code changed'):
        invoke(monkeypatch, source, '--dry-run')


def test_wrong_scope_heldout_selection_and_duplicate_ids_rejected(source, monkeypatch):
    _, argv = source
    for extra in (['--expected-admissions', '183'], ['--admission-ids', '103']):
        # Remove --all-development to test an explicit selection.
        monkeypatch.setattr(sys, 'argv', [v for v in argv if v != '--all-development'] + extra)
        with pytest.raises(data.Failure):
            run.configuration(run.arguments())
    path = source[0] / 'predictions.json'
    values = json.loads(path.read_text())
    path.write_text(json.dumps(values + values[:1]))
    with pytest.raises(data.Failure):
        setup_case(monkeypatch, source)


def test_context_preflight_never_truncates_or_calls_generation(source, monkeypatch):
    calls = server(monkeypatch, context=65536, count=65000)
    assert invoke(monkeypatch, source, '--preflight-only') == 1 and not calls
    assert invoke(monkeypatch, source) == 1 and not calls
    plan = json.loads((source[0] / 'out/preflight_plan.json').read_text())
    assert plan['needs_larger_context'] == ['101']


def test_fn_gold_code_can_be_classified_without_being_predicted(source, monkeypatch):
    case, _, _, _ = setup_case(monkeypatch, source)
    value = answer()
    first = value['issues'][0]
    first.update(difference_ids=['FP0001'], error_type='E02_UNSUPPORTED_CODE', is_replacement=False)
    second = copy.deepcopy(first)
    second.update(difference_ids=['FN0001'], error_type='E01_MISSING_DIAGNOSIS')
    value['issues'].append(second)
    parsed, _ = protocol.validate_content(json.dumps(value), case)
    assert parsed['issues'][1]['predicted_codes'] == []
    assert parsed['issues'][1]['gold_codes'] == ['I11.9']
    assert parsed['classification_status'] == 'classified'


def test_admission_union_can_be_exact_when_notes_are_not(source, monkeypatch):
    root, _ = source
    path = root / 'predictions.json'
    rows = json.loads(path.read_text())
    rows[1]['output'] = ['I11.9', 'Z87.891']
    rows[1]['targets'] = ['I10', 'Z87.891']
    path.write_text(json.dumps(rows))
    def forbidden(**kw):
        raise AssertionError('Exact-code controls must not call server')
    monkeypatch.setattr(run.httpx, 'Client', forbidden)
    assert invoke(monkeypatch, source) == 0
    summary = json.loads((root / 'out/summary.json').read_text())
    assert summary['deterministic_NA_admissions'] == 2
    assert summary['model_analyzed_admissions'] == 0
    assert summary['tokens_this_experiment_all_attempts']['total_tokens'] == 0


def test_patient_overlap_and_missing_evaluated_note_rejected(source, monkeypatch):
    root, argv = source
    path = root / 'manifest.csv'
    original = path.read_text()
    path.write_text(original.replace('103_31,103,31,3,test', '103_31,103,31,1,test'))
    with pytest.raises(data.Failure, match='Patient occurs'):
        setup_case(monkeypatch, source)
    path.write_text(original)
    path = root / 'notes.jsonl'
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    path.write_text('\n'.join(json.dumps(r) for r in rows if r['note_id'] != 11))
    with pytest.raises(data.Failure, match='missing from source'):
        setup_case(monkeypatch, source)


def test_omission_retry_feedback_contains_missing_ids(source, monkeypatch):
    def behavior(payload, n):
        if n == 1:
            value = answer()
            value['issues'][0].update(difference_ids=['FP0001'], is_replacement=False)
            return httpx.Response(200, json={'choices': [{'finish_reason': 'stop', 'message': {'content': json.dumps(value)}}],
                'usage': {'prompt_tokens': 150, 'completion_tokens': 200, 'total_tokens': 350}})
    calls = server(monkeypatch, behavior)
    assert invoke(monkeypatch, source) == 0
    assert len(calls) == 2
    assert 'Uncovered difference IDs: FN0001' in calls[1]['messages'][1]['content']


@pytest.mark.parametrize('kind', ['timeout', 'thinking'])
def test_fatal_mode_or_transport_error_stops_before_next_admission(source, monkeypatch, kind):
    path = source[0] / 'predictions.json'
    rows = json.loads(path.read_text())
    rows[2]['output'] = ['I11.0']
    path.write_text(json.dumps(rows))
    def behavior(payload, n):
        if kind == 'timeout':
            raise httpx.ReadTimeout('synthetic')
        return httpx.Response(200, json={
            'choices': [{'finish_reason': 'stop', 'message': {'content': json.dumps(answer()), 'reasoning': 'Unexpected reasoning'}}],
            'usage': {'prompt_tokens': 150, 'completion_tokens': 200, 'total_tokens': 350}})
    calls = server(monkeypatch, behavior)
    assert invoke(monkeypatch, source) == 1
    assert len(calls) == 1
    summary = json.loads((source[0] / 'out/summary.json').read_text())
    assert summary['attempted_but_incomplete_admissions'] == 1
    assert summary['not_attempted_admissions'] == 1


def test_incomplete_usage_is_unknown_not_a_zero_cost_success(source, monkeypatch):
    def behavior(payload, n):
        return httpx.Response(200, json={
            'choices': [{'finish_reason': 'stop', 'message': {'content': json.dumps(answer())}}],
            'usage': {'prompt_tokens': 150}})
    server(monkeypatch, behavior)
    assert invoke(monkeypatch, source) == 0
    summary = json.loads((source[0] / 'out/summary.json').read_text())
    assert summary['completed_admissions'] == 2
    assert summary['sent_attempts_without_usage'] == 1
    assert summary['tokens_this_experiment_all_attempts']['total_tokens'] == 0
    for bad in (None, {}, {'prompt_tokens': True, 'completion_tokens': 1, 'total_tokens': 2},
                {'prompt_tokens': 1, 'completion_tokens': 1, 'total_tokens': 3}):
        assert report.recorded_usage(bad) is None

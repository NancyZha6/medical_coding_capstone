"""Real official reference snapshot + synthetic cases; no live model calls."""
import copy
import json
from pathlib import Path

import httpx
import pytest

from gold_error_analysis import data, icd2022, protocol, run
from test_gold_analysis import source, setup_case, invoke, server, answer


def rewrite_predictions(source, predicted, gold):
    path = source[0] / 'predictions.json'
    rows = json.loads(path.read_text())
    rows[0].update(output=predicted, targets=gold)
    path.write_text(json.dumps(rows))


def test_pinned_edition_and_inherited_official_rule():
    bank, manifest = icd2022.load_reference()
    assert manifest['valid_codes'] == 72750
    assert manifest['entries'] == 95528
    assert manifest['release'] == 'ICD-10-CM FY2022 April 1 update'
    assert bank['rules']['G_IB_9']['location']['pdf_pages'] == [14]
    assert 'Combination Code' in bank['rules']['G_IB_9']['text']
    assert any(bank['rules'][r]['kind'] == 'useAdditionalCode'
               and 'N18.1-N18.6' in bank['rules'][r]['text'] for r in bank['codes']['E1122']['rule_ids'])
    assert bank['codes']['A000']['rule_ids']  # Inherited chapter/category context.
    assert len(bank['search_rule_ids']) > 200


@pytest.mark.parametrize('code,status', [('I10','valid'), (' i10 ','valid'), ('E11.9','valid'),
    ('E119','valid'), ('N18.3','nonassignable_header'), ('Z99.999','not_in_fy2022'),
    ('I.10','invalid_format'), ('E11..9','invalid_format'), ('not-a-code','invalid_format')])
def test_complete_code_lookup_and_format_only_normalization(code, status):
    bank, _ = icd2022.load_reference()
    check = icd2022.code_check(code, bank)
    assert check['status'] == status
    assert check['source_sha256'] == bank['sources']['order.txt']['sha256']


def test_invalid_fp_is_automatically_completed_without_any_server(source, monkeypatch):
    rewrite_predictions(source, ['N18.3'], [])
    monkeypatch.setattr(run.httpx, 'Client', lambda **kw: pytest.fail('No server should be contacted'))
    assert invoke(monkeypatch, source) == 0
    out = source[0] / 'out'
    summary = json.loads((out / 'summary.json').read_text())
    assert summary['completed_admissions'] == 2 and summary['model_analyzed_admissions'] == 0
    assert summary['deterministic_check_only_admissions'] == 1
    assert summary['verification_status_counts'] == {'automated_code_validity_check': 1}
    record = json.loads((out / 'records/101.json').read_text())
    issue = record['analysis']['issues'][0]
    assert issue['error_type'] == 'E07_INVALID_CODE'
    assert issue['verification']['lookup']['status'] == 'nonassignable_header'
    assert issue['evidence'] == []  # Authoritative code validity needs no invented clinical quote.
    assert invoke(monkeypatch, source, '--report-only') == 0


def test_automatic_invalid_fp_and_pending_fn_merge_once(source, monkeypatch):
    rewrite_predictions(source, ['N18.3'], ['I11.9'])
    def behavior(payload, n):
        branches = payload['structured_outputs']['json']['properties']['issues']['items']['anyOf']
        assert all('FP0001' not in b['properties']['difference_ids']['items']['enum'] for b in branches)
        assert all('E07_INVALID_CODE' not in b['properties']['error_type']['enum'] for b in branches)
        value = answer()
        value['issues'][0].update(difference_ids=['FN0001'], error_type='E01_MISSING_DIAGNOSIS', is_replacement=False)
        return httpx.Response(200, json={'choices': [{'finish_reason': 'stop', 'message': {'content': json.dumps(value)}}],
            'usage': {'prompt_tokens': 150, 'completion_tokens': 200, 'total_tokens': 350}})
    calls = server(monkeypatch, behavior)
    assert invoke(monkeypatch, source) == 0 and len(calls) == 1
    record = json.loads((source[0] / 'out/records/101.json').read_text())
    assert [i['error_type'] for i in record['analysis']['issues']] == ['E07_INVALID_CODE', 'E01_MISSING_DIAGNOSIS']
    assert [i['issue_id'] for i in record['analysis']['issues']] == ['I0001', 'I0002']
    assert invoke(monkeypatch, source, '--report-only') == 0


@pytest.mark.parametrize('anchor,stage', [('E11.22','N18.31'), ('I12.0','N18.6'), ('I12.9','N18.9')])
def test_narrow_additional_stage_check_is_automatic_and_explicitly_conditional(source, monkeypatch, anchor, stage):
    rewrite_predictions(source, [anchor], [anchor, stage])
    monkeypatch.setattr(run.httpx, 'Client', lambda **kw: pytest.fail('Formal code-set check must not call the model'))
    assert invoke(monkeypatch, source) == 0
    record = json.loads((source[0] / 'out/records/101.json').read_text())
    issue = record['analysis']['issues'][0]
    assert issue['error_type'] == 'E06_GUIDELINE_COMBINATION_ERROR'
    assert issue['verification']['status'] == 'automated_code_set_check'
    assert issue['verification']['clinical_applicability'] == 'not_independently_verified'
    assert issue['rule_evidence'][0]['source_file'] == 'tabular.xml'
    assert issue['difference_items'][0]['code'] == stage


@pytest.mark.parametrize('pred,gold', [
    (['E11.22'], ['N18.31']),  # No shared anchor.
    (['E11.22','N18.4'], ['E11.22','N18.31']),  # Conflicting stage, not a missing-additional-code proof.
    (['I12.0'], ['I12.0','N18.31']),  # Stage outside this anchor's stated range.
    (['I12.9'], ['I12.9','N18.6']),
    (['E11.22'], ['E11.22','N18.3']),  # Reference header cannot establish a valid FN stage.
])
def test_formal_rules_do_not_guess_applicability(source, monkeypatch, pred, gold):
    rewrite_predictions(source, pred, gold)
    case, _, _, _ = setup_case(monkeypatch, source)
    assert not case['automatic_issues']
    assert case['model_differences']


def test_rule_grounded_model_assessment_does_not_become_automated_verification(source, monkeypatch):
    def behavior(payload, n):
        value = answer()
        value['issues'][0].update(error_type='E06_GUIDELINE_COMBINATION_ERROR', rule_refs=['G_IB_9'])
        return httpx.Response(200, json={'choices': [{'finish_reason': 'stop', 'message': {'content': json.dumps(value)}}],
            'usage': {'prompt_tokens': 150, 'completion_tokens': 200, 'total_tokens': 350}})
    server(monkeypatch, behavior)
    assert invoke(monkeypatch, source) == 0
    record = json.loads((source[0] / 'out/records/101.json').read_text())
    issue = record['analysis']['issues'][0]
    assert issue['verification']['status'] == 'rule_grounded_model_assessment'
    assert issue['verification']['rule_text_verified'] is True
    assert issue['verification']['clinical_applicability'] == 'model_assessed_not_independently_verified'
    assert issue['rule_evidence'][0]['release'] == icd2022.RELEASE


def test_related_chapter_passages_are_retrieved_with_exact_pdf_locations(source, monkeypatch):
    rewrite_predictions(source, ['E11.22', 'N18.4'], ['E11.22', 'N18.31'])
    case, _, _, _ = setup_case(monkeypatch, source)
    context = case['reference_context']
    assert 0 < len(context['retrieved_guideline_ids']) <= 4
    for rid in context['retrieved_guideline_ids']:
        rule = context['rules'][rid]
        assert rule['source_file'] == 'guidelines.pdf'
        assert rule['location']['pdf_page'] >= 7
        assert rule['location']['end_char'] > rule['location']['start_char']
    assert any(context['rules'][r]['location']['pdf_page'] >= 19 for r in context['retrieved_guideline_ids'])


def test_inclusion_term_alone_cannot_establish_an_e06_rule(source, monkeypatch):
    case, _, _, _ = setup_case(monkeypatch, source)
    case = copy.deepcopy(case)
    case['reference_context']['rules']['T_TEST'] = {'kind': 'inclusionTerm', 'text': 'A description only'}
    value = answer()
    value['issues'][0].update(error_type='E06_GUIDELINE_COMBINATION_ERROR', rule_refs=['T_TEST'])
    with pytest.raises(data.Failure, match='operative coding rule'):
        protocol.validate_content(json.dumps(value), case)


@pytest.mark.parametrize('change', ['unknown_rule','duplicate_rule','missing_rule','model_invalid_category'])
def test_rule_reference_validation_and_python_only_invalid_category(source, monkeypatch, change):
    case, _, _, _ = setup_case(monkeypatch, source)
    value = answer()
    issue = value['issues'][0]
    if change == 'unknown_rule': issue['rule_refs'] = ['G_INVENTED']
    elif change == 'duplicate_rule': issue['rule_refs'] = ['G_IB_9', 'G_IB_9']
    elif change == 'missing_rule': issue['error_type'] = 'E06_GUIDELINE_COMBINATION_ERROR'
    else: issue['error_type'] = 'E07_INVALID_CODE'
    with pytest.raises(data.Failure):
        protocol.validate_content(json.dumps(value), case)


def test_resource_drift_and_baseline_xml_mismatch_fail_closed(tmp_path, source, monkeypatch):
    resource = tmp_path / 'changed_reference'
    resource.mkdir()
    for name in ['reference.json.gz', 'manifest.json']:
        (resource / name).write_bytes((icd2022.DEFAULT_REFERENCE_DIR / name).read_bytes())
    with (resource / 'reference.json.gz').open('ab') as handle:
        handle.write(b'changed')
    with pytest.raises(data.Failure, match='snapshot'):
        icd2022.load_reference(str(resource))
    wrong = tmp_path / 'wrong.xml'
    wrong.write_text('<version>2025</version>')
    with pytest.raises(data.Failure, match='Baseline XML differs'):
        invoke(monkeypatch, source, '--baseline-icd-xml', str(wrong), '--dry-run')

"""Synthetic source/evidence cases and mock API calls; no real inference."""
import csv
import json
from pathlib import Path

import httpx
import pytest

from clh_refinement.client import ModelClient, usage_summary
from clh_refinement.data import Failure, atomic_json, digest, prepare
from clh_refinement.evaluate import admission_union, changes, metrics
from clh_refinement.protocol import (apply_correction, audit_messages, audit_schema,
    routed_tools, validate_audit)
from clh_refinement.reference import OfficialRetriever
from clh_refinement.run import DEFAULTS, ROOT, make_config, refine


@pytest.fixture(scope='module')
def ref():
    return OfficialRetriever()


@pytest.fixture
def case():
    return {'aid': '10_100', 'note_id': '100', 'hadm_id': '10', 'subject_id': '1', 'split': 'development',
            'notes': [{'note_id': '100', 'note_type': 'discharge',
                       'text': 'Documented hypertension and hyperlipidemia. Diabetes is explicitly ruled out.'}],
            'predicted_codes': ['I10']}


def issue(kind='E01', iid='I1', affected=None, certainty='clear'):
    return {'issue_id': iid, 'issue_type': kind, 'affected_codes': affected or [],
            'clinical_concept': 'Hyperlipidemia, unspecified', 'evidence_refs': ['N0P0'],
            'reason': 'Documented concept requires review.', 'recommended_action': 'retrieve_codes', 'certainty': certainty}


def audit(case, issues=None):
    return {'coverage': {c: {'status': 'supported', 'evidence_refs': ['N0P0'], 'reason': 'Documented.'}
                         for c in case['predicted_codes']},
            'text_review_summary': 'Scanned diagnoses, modifiers, history, status and medication information.',
            'issues': [issue()] if issues is None else issues}


def decision(action='add', old=None, new=None, certainty='clear'):
    return {'action': action, 'old_codes': old or [], 'new_codes': ['E78.5'] if new is None else new,
            'evidence_refs': ['N0P0'], 'rule_refs': [], 'certainty': certainty, 'reason': 'Explicit diagnosis supported.'}


def fake_inputs(tmp_path):
    manifest = tmp_path/'manifest.csv'
    rows = [dict(aid='10_100', note_id='100', hadm_id='10', subject_id='1', split='development'),
            dict(aid='20_200', note_id='200', hadm_id='20', subject_id='2', split='test')]
    with manifest.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=rows[0]); w.writeheader(); w.writerows(rows)
    predictions = tmp_path/'baseline.json'
    atomic_json(predictions, [{'aid': '10_100', 'output': ['I10'], 'targets': ['SECRET_GOLD']},
                              {'aid': '20_200', 'output': [], 'targets': []}])
    notes = tmp_path/'notes.jsonl'
    notes.write_text('\n'.join(json.dumps(r) for r in [
        {'hadm_id': 10, 'note_id': 100, 'subject_id': 1, 'text': 'Hypertension.'},
        {'hadm_id': 10, 'note_id': 101, 'subject_id': 1, 'text': 'EXTRA_SOURCE_MUST_NOT_ENTER'},
        {'hadm_id': 20, 'note_id': 200, 'subject_id': 2, 'text': 'HELD_OUT_MUST_NOT_ENTER'}]))
    return {**DEFAULTS, 'manifest': str(manifest), 'predictions': str(predictions), 'notes': str(notes),
            'expected_baseline_notes': 2}


def test_runtime_is_invariant_to_gold_and_excludes_extra_notes(tmp_path, ref):
    settings = fake_inputs(tmp_path)
    first, cohort = prepare(settings)
    raw = json.loads(Path(settings['predictions']).read_text())
    raw[0]['targets'] = {'deliberately': 'not even a code list'}
    raw[0]['gold_evidence_spans'] = 'SECRET_SPAN'
    raw[0]['previous_error_analysis'] = 'SECRET_CLASSIFICATION'
    atomic_json(settings['predictions'], raw)
    second, _ = prepare(settings)
    assert first == second
    messages = audit_messages(first['10_100'], ref, 'test')
    serialized = json.dumps(messages)
    assert all(s not in serialized for s in ['SECRET', 'EXTRA_SOURCE', 'HELD_OUT', 'targets', 'gold_codes'])
    assert cohort['selected_notes'] == 1
    assert set(first) == {'10_100'}


def test_patient_split_leakage_rejected(tmp_path):
    settings = fake_inputs(tmp_path)
    p = Path(settings['manifest'])
    p.write_text(p.read_text().replace('20,2,test', '20,1,test'))
    with pytest.raises(Failure, match='across splits'):
        prepare(settings)


def test_schema_requires_all_existing_codes(case):
    assert audit_schema(case)['properties']['coverage']['required'] == ['I10']
    obj = audit(case); obj['coverage'] = {}
    with pytest.raises(Failure, match='Every predicted'):
        validate_audit(json.dumps(obj), case)


def test_fabricated_evidence_rejected(case):
    obj = audit(case); obj['issues'][0]['evidence_refs'] = ['NOT_A_SOURCE']
    with pytest.raises(Failure, match='Evidence'):
        validate_audit(json.dumps(obj), case)


def test_official_retrieval_and_invalid_headers(ref):
    assert ref.retrieve('Essential primary hypertension')[0]['code'] == 'I10'
    assert 'E78.5' in [c['code'] for c in ref.retrieve('Hyperlipidemia, unspecified')]
    assert ref.valid_only(['I10', 'E11', 'NOT_A_CODE']) == ['I10']


def test_controller_adds_only_valid_retrieved_code(case, ref):
    a = audit(case); tools = routed_tools(case, a, ref)
    final, trace = apply_correction(json.dumps({'decisions': {'I1': decision()}}), case, a, tools, ref)
    assert final == ['E78.5', 'I10']
    assert trace[0]['applied']
    assert trace[0]['supporting_text'][0]['quote'] == case['notes'][0]['text']


@pytest.mark.parametrize('new', [['FAKE.CODE'], ['E11'], ['Z99.89']])
def test_invalid_or_unretrieved_addition_is_not_applied(case, ref, new):
    a = audit(case); tools = routed_tools(case, a, ref)
    final, trace = apply_correction(json.dumps({'decisions': {'I1': decision(new=new)}}), case, a, tools, ref)
    assert final == ['I10']
    assert trace[0]['rejection_reason']


def test_uncertain_issue_defers_even_if_controller_claims_clear(case, ref):
    a = audit(case, [issue(certainty='uncertain')]); tools = routed_tools(case, a, ref)
    final, trace = apply_correction(json.dumps({'decisions': {'I1': decision()}}), case, a, tools, ref)
    assert final == ['I10']
    assert not trace[0]['applied']


def test_different_types_route_to_different_actions(case, ref):
    a = audit(case, [issue('E02','I1',['I10']), issue('E05','I2',['I10']), issue('E06','I3',['I10'])])
    tools = routed_tools(case, a, ref)
    assert [tools[k]['route'] for k in tools] == ['reextract_evidence', 'compare_candidates', 'retrieve_rules_and_candidates']


def test_missing_concept_cannot_delete_original(case, ref):
    a = audit(case); tools = routed_tools(case, a, ref)
    final, trace = apply_correction(json.dumps({'decisions': {'I1': decision('delete', ['I10'], [])}}), case, a, tools, ref)
    assert final == ['I10'] and not trace[0]['applied']


def test_e02_cannot_delete_supported_coverage(case, ref):
    a = audit(case, [issue('E02', affected=['I10'])]); tools = routed_tools(case, a, ref)
    final, trace = apply_correction(json.dumps({'decisions': {'I1': decision('delete', ['I10'], [])}}), case, a, tools, ref)
    assert final == ['I10'] and 'unsupported coverage' in trace[0]['rejection_reason']


def setup_client(tmp_path, case, responses):
    for name in ('attempts','stages'):
        (tmp_path/name).mkdir(exist_ok=True)
    calls=[]
    def handler(request):
        if request.url.path == '/v1/models':
            return httpx.Response(200, json={'data':[{'id':'qwen38-27b','root':DEFAULTS['expected_model_root'],'max_model_len':65536}]})
        if request.url.path == '/tokenize':
            return httpx.Response(200, json={'count':100})
        if request.url.path == '/v1/chat/completions':
            payload=json.loads(request.content); calls.append(payload)
            value = responses.pop(0)
            if isinstance(value, Exception):
                raise value
            content, finish = value
            return httpx.Response(200, json={'choices':[{'finish_reason':finish, 'message':{'content':json.dumps(content)}}],
                'usage':{'prompt_tokens':100,'completion_tokens':20,'total_tokens':120}})
        raise AssertionError(request.url)
    client=ModelClient(tmp_path,DEFAULTS,'config',httpx.Client(transport=httpx.MockTransport(handler)))
    return client,calls


def test_one_audit_one_controller_then_resume_without_model_calls(tmp_path,case,ref):
    a=audit(case)
    client,calls=setup_client(tmp_path,case,[(a,'stop'),({'decisions':{'I1':decision()}},'stop')])
    prompts={name:(ROOT/'prompts'/f'{name}.txt').read_text() for name in ('auditor','controller')}
    result=refine(case,ref,client,prompts,DEFAULTS)
    assert result['final_codes']==['E78.5','I10']
    assert len(calls)==2
    again=refine(case,ref,client,prompts,DEFAULTS)
    assert result==again and len(calls)==2
    assert usage_summary(tmp_path)['recorded_api_tokens_all_attempts']['total_tokens']==240
    assert all(p['chat_template_kwargs']=={'enable_thinking':False} for p in calls)
    assert all(p['temperature']==0 and p['seed']==1 for p in calls)


def test_only_truncation_increases_budget(tmp_path,case):
    a=audit(case,[])
    client,calls=setup_client(tmp_path,case,[(a,'length'),(a,'stop')])
    client.call(case['aid'],'audit',lambda feedback:[{'role':'user','content':'test'}],audit_schema(case),lambda s:validate_audit(s,case))
    assert [p['max_tokens'] for p in calls]==[4096,8192]
    assert usage_summary(tmp_path)['recorded_api_tokens_all_attempts']['total_tokens']==240


def test_schema_retry_keeps_budget(tmp_path,case):
    a=audit(case,[])
    client,calls=setup_client(tmp_path,case,[({},'stop'),(a,'stop')])
    client.call(case['aid'],'audit',lambda feedback:[{'role':'user','content':'test'}],audit_schema(case),lambda s:validate_audit(s,case))
    assert [p['max_tokens'] for p in calls]==[4096,4096]


def test_context_cap_and_no_truncation(tmp_path,case):
    client,_=setup_client(tmp_path,case,[])
    client.connect();client.context=2100
    with pytest.raises(Failure,match='no note text was truncated'):
        client.plan([{'role':'user','content':'test'}],4096)


def test_timeout_is_unknown_usage_and_not_automatically_resent(tmp_path,case):
    client,calls=setup_client(tmp_path,case,[httpx.ReadTimeout('timeout')])
    call=lambda:client.call(case['aid'],'audit',lambda f:[{'role':'user','content':'x'}],audit_schema(case),lambda s:None)
    with pytest.raises(Failure,match='Inspect server'):
        call()
    assert len(calls)==1
    assert usage_summary(tmp_path)['sent_attempts_without_usage']==1
    assert not usage_summary(tmp_path)['accounting_complete']
    with pytest.raises(Failure,match='unconfirmed'):
        call()
    assert len(calls)==1


def test_admission_union_and_harm_accounting():
    rows=[dict(aid='10_1',hadm_id='10',subject_id='1',split='development',
               baseline=['I10','E11'],validity=['I10'],refined=['I10','E78.5'],gold=['I10','E78.5']),
          dict(aid='10_2',hadm_id='10',subject_id='1',split='development',
               baseline=['I10'],validity=['I10'],refined=['E11.9'],gold=['I10'])]
    assert changes(rows,'refined')=={'corrected_FP':1,'corrected_FN':1,'new_FP':1,'deleted_TP':1,'changed_units':2}
    admission=admission_union(rows)
    assert len(admission)==1
    assert metrics(admission,'refined')['FN']==0  # Other note preserves the admission's hypertension.
    assert metrics(admission,'refined')['FP']==1
    assert metrics(admission,'baseline')['FN']==1


def test_changed_saved_attempt_is_rejected_without_api(tmp_path,case):
    a=audit(case,[])
    client,calls=setup_client(tmp_path,case,[(a,'stop')])
    call=lambda:client.call(case['aid'],'audit',lambda f:[{'role':'user','content':'x'}],audit_schema(case),lambda s:validate_audit(s,case))
    call()
    p=next((tmp_path/'attempts').glob('*.json'))
    row=json.loads(p.read_text());row['usage']['total_tokens']=0;atomic_json(p,row)
    with pytest.raises(Failure,match='fingerprint'):
        call()
    assert len(calls)==1


@pytest.mark.parametrize('valid',[True,False])
def test_cli_checkpoint_status_and_gold_evaluator(tmp_path,ref,monkeypatch,valid):
    import clh_refinement.run as runner
    from clh_refinement.evaluate import load_evaluation
    import sys
    settings=fake_inputs(tmp_path)
    cases,_=prepare(settings)
    case=cases['10_100']
    responses=[(audit(case,[]),'stop')] if valid else [({},'stop')]*3
    calls=[]
    def factory(output,saved,config_hash):
        c,seen=setup_client(output,case,responses)
        c.config_hash=config_hash
        calls.append(seen)
        return c
    monkeypatch.setattr(runner,'ModelClient',factory)
    output=tmp_path/'run'
    argv=['run','--output-dir',str(output),'--expected-baseline-notes','2']
    for key in ['predictions','notes','manifest']:
        argv+=['--'+key,settings[key]]
    monkeypatch.setattr(sys,'argv',argv)
    assert runner.main()==(0 if valid else 1)
    summary=json.loads((output/'summary.json').read_text())
    assert summary['completed_notes']==int(valid)
    assert summary['failed_or_incomplete']==int(not valid)
    assert summary['recorded_api_tokens_all_attempts']['total_tokens']==(120 if valid else 360)
    rows,statuses,partial=load_evaluation(output,Path(settings['predictions']),Path(settings['manifest']))
    assert len(rows)==1 and partial==0
    assert rows[0]['gold']==['SECRET_GOLD']  # Gold first enters here, only in the evaluator.
    assert 'SECRET_GOLD' not in (output/'runtime_cases.json').read_text()
    assert runner.main()==(0 if valid else 1)  # No retry-failed flag: no resubmission.
    assert len(calls[0])==(1 if valid else 3)
    assert len(calls[1])==0


def test_controller_context_deduplicates_full_rule_text(case,ref):
    from clh_refinement.protocol import controller_messages
    a=audit(case,[issue(iid='I1'),issue(iid='I2')])
    tools=routed_tools(case,a,ref)
    obj=json.loads(controller_messages(case,a,tools,'test')[1]['content'])
    assert 'official_rules_by_id' in obj
    assert 'official_reference' not in obj['routed_tools']['I1']
    assert 'source_passages' not in obj['routed_tools']['I1']
    assert case['notes'][0]['text'] in obj['clinical_note_with_evidence_ids']

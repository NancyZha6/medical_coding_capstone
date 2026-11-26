"""Synthetic clinical distinctions and mocked APIs; no validation/test examples."""
from copy import deepcopy
import csv
import json
import os
from pathlib import Path
import subprocess
import sys

import httpx
import pytest

from clh_refinement.data import Failure, atomic_json, catalogue, digest, prepare
from clh_refinement.client import usage_summary
from clh_refinement.reference import OfficialRetriever as V1Retriever
from clh_refinement_v2a_r1.reference import OfficialRetriever, canonical_codes
from clh_refinement_v2a_r1 import METHOD
from clh_refinement_v2a_r1.run import DEFAULTS, make_config, main
from clh_refinement_v2a_r1.pipeline import refine
from clh_refinement_v2a_r1.client import ModelClient
from clh_refinement_v2a_r1.protocol import (validate_audit, validate_proposals,
    validate_verification, apply_verified, align_quote, verifier_messages, routing_audit)
from clh_refinement_v2a_r1.schema import audit_schema, verification_schema

ROOT=Path(__file__).resolve().parents[1]


@pytest.fixture(scope='module')
def ref():return OfficialRetriever()


@pytest.fixture
def case():
    return dict(aid='10_100',hadm_id='10',note_id='100',subject_id='1',split='development',
        predicted_codes=['I10'],notes=[dict(note_id='100',note_type='Discharge summary',
        text='Hypertension is documented. Hyperlipidemia is documented. No current asthma.')])


def audit_wire(case, kind='E01', affected=None):
    return {'coverage':{c:dict(status='supported',evidence_refs=['N0P0'],reason='Documented diagnosis')
                        for c in case['predicted_codes']},'text_review_summary':'Reviewed both directions',
        'issues':[dict(issue_id='I1',issue_type=kind,affected_codes=affected or [],
            clinical_concept='Hyperlipidemia',evidence_refs=['N0P0'],reason='Documented concept',
            recommended_action='retrieve_codes' if kind=='E01' else 'compare_candidates',
            clinical_support='clear',coding_uncertainty='code_mapping',
            evidence=dict(basis='diagnosis_statement',assertion='affirmed',temporality='current',
                experiencer='patient',attributes=[],coding_uncertainties=[]))]}


def proposal(action='add',old=None,new=None):
    return {'decisions':{'I1':dict(action=action,old_codes=old or [],new_codes=['E78.5'] if new is None else new,
        evidence_refs=['N0P0'],rule_refs=[],certainty='clear',reason='INTERNAL_CONTROLLER_RATIONALE')}}


def tools(ref,codes=None):
    return {'I1':dict(route='retrieve_codes',candidates=[dict(code=c) for c in (codes or ['E78.5'])],
        official_reference=ref.context(codes or ['E78.5']))}


def code_review(quote='Hyperlipidemia is documented.'):
    return dict(status='supported',concept='Hyperlipidemia',basis='diagnosis_statement',
        assertion='affirmed',temporality='current',experiencer='patient',at_discharge=False,
        evidence=[dict(evidence_ref='N0P0',quote=quote)],attributes=[],convention_refs=[],
        attributes_checked=True,contradictory_context_checked=True,reason='Evidence supports code')


def review(new=None, old=False):
    return {'checks':{'I1':dict(status='supported',new_codes={'E78.5':code_review()} if new is None else new,
        removal_status='justified' if old else 'not_requested',
        removal_basis='documented_specificity' if old else 'not_requested',
        removal_evidence=[dict(evidence_ref='N0P0',quote='Hypertension is documented.')] if old else [],
        whole_note_reviewed=True,scope_preserved=True,rules_applicable=True,convention_refs=[],
        reason='Per-edit review completed')}}


def normalized_proposal(case,ref,wire=None,aw=None):
    audit=validate_audit(json.dumps(aw or audit_wire(case)),case)
    ts=tools(ref)
    result=validate_proposals(json.dumps(wire or proposal()),case,audit,ts,ref)
    return audit,ts,result


def test_supported_addition_is_committed_only_after_verification(case,ref):
    audit,ts,p=normalized_proposal(case,ref)
    assert case['predicted_codes']==['I10']
    verified=validate_verification(json.dumps(review()),case,p['eligible'],
                                   {'I1':ref.verification_context(['E78.5'])})
    final,trace=apply_verified(case,audit,ts,p,verified)
    assert final==['E78.5','I10'] and trace[0]['applied']


@pytest.mark.parametrize('field,value',[
    ('basis','indirect_only'),('experiencer','family'),('assertion','negated'),
    ('temporality','unknown'),('attributes_checked',False),('contradictory_context_checked',False),
    ('status','uncertain')])
def test_clear_confidence_cannot_override_failed_evidence_dimensions(case,ref,field,value):
    _,_,p=normalized_proposal(case,ref);wire=review()
    wire['checks']['I1']['new_codes']['E78.5'][field]=value
    v=validate_verification(json.dumps(wire),case,p['eligible'],{'I1':ref.verification_context(['E78.5'])})
    assert not v['I1']['accepted']


def test_default_attribute_requires_real_provided_convention(case,ref):
    _,_,p=normalized_proposal(case,ref);wire=review();ctx=ref.verification_context(['E78.5'])
    attribute=dict(name='specificity',value='unspecified',provenance='official_convention',
                   evidence_refs=[],convention_refs=[])
    wire['checks']['I1']['new_codes']['E78.5']['attributes']=[attribute]
    assert not validate_verification(json.dumps(wire),case,p['eligible'],{'I1':ctx})['I1']['accepted']
    attribute['convention_refs']=[next(k for k in ctx['conventions'] if k.startswith('IDX:'))]
    assert validate_verification(json.dumps(wire),case,p['eligible'],{'I1':ctx})['I1']['accepted']


def test_quote_relocation_preserves_a_supported_diagnosis(case,ref):
    case['notes'][0]['text']='Unrelated source text. '*45+'\nHyperlipidemia is documented.'
    assert len(catalogue(case)[0])>1
    _,_,p=normalized_proposal(case,ref)
    v=validate_verification(json.dumps(review()),case,p['eligible'],{'I1':ref.verification_context(['E78.5'])})
    assert v['I1']['accepted'] and v['I1']['relocated']
    q=v['I1']['code_checks']['E78.5']['source_evidence'][0]
    assert q['evidence_ref']!='N0P0' and case['notes'][0]['text'][q['start']:q['end']]==q['quote']


def test_unique_whitespace_alignment_never_repairs_words(case):
    case['notes'][0]['text']='Documented\n  hyperlipidemia.'
    q=align_quote(dict(evidence_ref='N0P0',quote='Documented hyperlipidemia.'),case)
    assert q['quote']=='Documented\n  hyperlipidemia.'
    with pytest.raises(Failure):align_quote(dict(evidence_ref='N0P0',quote='Documented hyperlipidaemia.'),case)
    with pytest.raises(Failure):align_quote(dict(evidence_ref='N9P9',quote='Documented'),case)


def test_ambiguous_relocation_is_not_silently_assigned(case):
    case['notes'][0]['text']='Unrelated. '*100+'\nHyperlipidemia.\nHyperlipidemia.'
    with pytest.raises(Failure,match='ambiguous'):
        align_quote(dict(evidence_ref='N0P0',quote='Hyperlipidemia.'),case)


def test_atomic_replacement_preserves_old_code_when_new_code_uncertain(case,ref):
    audit,ts,p=normalized_proposal(case,ref,proposal('replace',['I10']),audit_wire(case,'E05',['I10']))
    wire=review(old=True);wire['checks']['I1']['new_codes']['E78.5']['status']='uncertain'
    v=validate_verification(json.dumps(wire),case,p['eligible'],{'I1':ref.verification_context(['I10','E78.5'])})
    final,trace=apply_verified(case,audit,ts,p,v)
    assert final==['I10'] and not trace[0]['applied']


def test_excludes2_alone_never_justifies_removal(case,ref):
    _,_,p=normalized_proposal(case,ref,proposal('replace',['I10']),audit_wire(case,'E05',['I10']))
    ctx=ref.verification_context(['I10','E78.5']);ctx['conventions']['X2']=dict(kind='excludes2',text='Not included here')
    wire=review(old=True);wire['checks']['I1'].update(removal_basis='official_coding_rule',convention_refs=['X2'])
    v=validate_verification(json.dumps(wire),case,p['eligible'],{'I1':ctx})
    assert not v['I1']['accepted'] and 'Excludes2' in v['I1']['rejection_reason']


def test_uncertain_discharge_convention_is_not_applied_to_progress_notes(case,ref):
    _,_,p=normalized_proposal(case,ref);wire=review();c=wire['checks']['I1']['new_codes']['E78.5']
    c.update(assertion='uncertain',basis='inpatient_discharge_uncertainty',at_discharge=True,
             convention_refs=['CTX:inpatient_uncertain'])
    ctx={'I1':ref.verification_context(['E78.5'])}
    assert validate_verification(json.dumps(wire),case,p['eligible'],ctx)['I1']['accepted']
    case['notes'][0]['note_type']='Physician progress note'
    assert not validate_verification(json.dumps(wire),case,p['eligible'],ctx)['I1']['accepted']


def test_duplicate_evidence_is_normalized_but_unknown_ids_still_fail(case):
    wire=audit_wire(case);wire['issues'][0]['evidence_refs']*=2
    a=validate_audit(json.dumps(wire),case)
    assert a['issues'][0]['evidence_refs']==['N0P0'] and a['evidence_normalizations']
    wire['issues'][0]['evidence_refs']=['N9P9']
    with pytest.raises(Failure):validate_audit(json.dumps(wire),case)


def test_verifier_cannot_invent_codes_and_does_not_receive_controller_rationale(case,ref):
    a,_,p=normalized_proposal(case,ref);contexts={'I1':ref.verification_context(['E78.5'])}
    serialized=json.dumps(verifier_messages(case,a,p['eligible'],contexts,'system'))
    assert 'INTERNAL_CONTROLLER_RATIONALE' not in serialized and 'targets' not in serialized
    wire=review();wire['checks']['I1']['new_codes']['J45.909']=code_review()
    with pytest.raises(Failure):validate_verification(json.dumps(wire),case,p['eligible'],contexts)


def make_output(tmp_path):
    for name in ['stages','attempts','records','sessions']:(tmp_path/name).mkdir(exist_ok=True)


def raw(content,finish='stop'):
    return {'choices':[dict(finish_reason=finish,message={'content':json.dumps(content)})],
            'usage':dict(prompt_tokens=40,completion_tokens=20,total_tokens=60)}


def test_mock_api_full_pipeline_resume_and_separate_verifier_accounting(case,ref,tmp_path):
    make_output(tmp_path);queue=[audit_wire(case),proposal(),review()];requests=[]
    def handler(request):
        payload=json.loads(request.content) if request.content else {}
        if request.url.path.endswith('/models'):
            return httpx.Response(200,json={'data':[dict(id='qwen38-27b',root=DEFAULTS['expected_model_root'],max_model_len=65536)]})
        if request.url.path.endswith('/tokenize'):return httpx.Response(200,json={'count':50})
        requests.append(payload)
        return httpx.Response(200,json=raw(queue.pop(0)))
    transport=httpx.MockTransport(handler);client=ModelClient(tmp_path,DEFAULTS,'fixed',httpx.Client(transport=transport))
    prompts={k:(ROOT/'prompts'/f'{k}.txt').read_text() for k in ['auditor','controller','verifier']}
    first=refine(case,ref,client,prompts,DEFAULTS)
    assert first['final_codes']==['E78.5','I10'] and len(requests)==3
    assert requests[-1]['chat_template_kwargs']=={'enable_thinking':False}
    assert all(p['temperature']==0 and 'targets' not in json.dumps(p['messages']) for p in requests)
    again=refine(case,ref,client,prompts,DEFAULTS)
    assert first==again and len(requests)==3
    usage=usage_summary(tmp_path)
    assert usage['tokens_by_stage']['verifier']['total_tokens']==60
    assert usage['recorded_api_tokens_all_attempts']['total_tokens']==180 and usage['accounting_complete']


def test_verifier_failure_never_sends_another_request_on_resume(case,ref,tmp_path):
    make_output(tmp_path);sent=[]
    def handler(request):
        if request.url.path.endswith('/models'):
            return httpx.Response(200,json={'data':[dict(id='qwen38-27b',root=DEFAULTS['expected_model_root'],max_model_len=65536)]})
        if request.url.path.endswith('/tokenize'):return httpx.Response(200,json={'count':50})
        sent.append(request);return httpx.Response(200,json=raw({},'length'))
    client=ModelClient(tmp_path,DEFAULTS,'fixed',httpx.Client(transport=httpx.MockTransport(handler)))
    with pytest.raises(Failure):client.call(case['aid'],'verifier',lambda f:[],{},lambda c:None)
    with pytest.raises(Failure,match='one verifier request'):client.call(case['aid'],'verifier',lambda f:[],{},lambda c:None)
    assert len(sent)==1 and usage_summary(tmp_path)['recorded_api_tokens_all_attempts']['total_tokens']==60


def test_no_proposed_changes_skip_verifier(case,ref):
    class Fake:
        def __init__(self):self.stages=[]
        def call(self,aid,stage,messages,schema,validator):
            self.stages.append(stage)
            wire=audit_wire(case);wire['issues']=[]
            return validator(json.dumps(wire))
    client=Fake();prompts=dict(auditor='a',controller='c',verifier='v')
    result=refine(case,ref,client,prompts,DEFAULTS)
    assert result['final_codes']==['I10'] and client.stages==['audit']


def test_retrieval_candidate_identities_and_ranking_are_unchanged(ref):
    original=V1Retriever()
    for query in ['hyperlipidemia','left lower limb cellulitis','chronic kidney disease']:
        old=original.retrieve(query,limit=8);new=ref.retrieve(query,limit=8)
        assert canonical_codes([r['code'] for r in old],ref.bank)==sorted(r['code'] for r in new)
        assert [r['retrieval_score'] for r in old]==[r['retrieval_score'] for r in new]


def test_cli_refuses_validation_test_and_v1_output_before_inference(tmp_path):
    for split in ['validation','test']:
        r=subprocess.run([sys.executable,'-m','clh_refinement_v2a_r1.run','--output-dir',str(tmp_path/split),
                          '--split',split],capture_output=True,text=True)
        assert r.returncode!=0 and 'invalid choice' in r.stderr and not (tmp_path/split).exists()
    folder=tmp_path/'old';folder.mkdir();atomic_json(folder/'config.json',{'method':'v1'})
    r=subprocess.run([sys.executable,'-m','clh_refinement_v2a_r1.run','--output-dir',str(folder)],capture_output=True,text=True)
    assert r.returncode!=0 and 'another version' in r.stderr


def write_inputs(tmp_path):
    folder=tmp_path/'inputs';folder.mkdir()
    rows=[dict(aid='10_100',note_id='100',hadm_id='10',subject_id='1',split='development'),
          dict(aid='20_200',note_id='200',hadm_id='20',subject_id='2',split='validation')]
    manifest=folder/'manifest.csv'
    with manifest.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    predictions=folder/'predictions.json'
    atomic_json(predictions,[dict(aid='10_100',output=['I10'],targets={'LEAKAGE_SENTINEL':'not even a list'}),
                             dict(aid='20_200',output=[],targets=['LEAKAGE_SENTINEL'])])
    notes=folder/'notes.jsonl'
    notes.write_text('\n'.join(json.dumps(r) for r in [
        dict(hadm_id=10,note_id=100,subject_id=1,note_type='Discharge summary',
             text='Hypertension is documented. Hyperlipidemia is documented. No current asthma.'),
        dict(hadm_id=20,note_id=200,subject_id=2,note_type='General',text='OTHER_SPLIT_MUST_NOT_ENTER')]))
    return predictions,notes,manifest


def test_full_runner_is_gold_blind_and_evaluator_is_separate(case,ref,tmp_path,monkeypatch):
    import clh_refinement_v2a_r1.run as runner
    from clh_refinement_v2a_r1.evaluate import evaluate
    pred,notes,manifest=write_inputs(tmp_path);output=tmp_path/'run'
    queue=[audit_wire(case),proposal(),review()];sent=[]
    def handler(request):
        if request.url.path.endswith('/models'):
            return httpx.Response(200,json={'data':[dict(id='qwen38-27b',root=DEFAULTS['expected_model_root'],max_model_len=65536)]})
        if request.url.path.endswith('/tokenize'):return httpx.Response(200,json={'count':50})
        payload=json.loads(request.content);sent.append(payload)
        assert 'LEAKAGE_SENTINEL' not in json.dumps(payload) and 'OTHER_SPLIT_MUST_NOT_ENTER' not in json.dumps(payload)
        return httpx.Response(200,json=raw(queue.pop(0)))
    monkeypatch.setattr(runner,'ModelClient',lambda out,settings,h:ModelClient(out,settings,h,
                        httpx.Client(transport=httpx.MockTransport(handler))))
    argv=['run','--output-dir',str(output),'--predictions',str(pred),'--notes',str(notes),
          '--manifest',str(manifest),'--expected-baseline-notes','2']
    monkeypatch.setattr(sys,'argv',argv)
    assert runner.main()==0 and len(sent)==3
    assert runner.main()==0 and len(sent)==3
    summary=json.loads((output/'summary.json').read_text())
    assert summary['method']==METHOD
    assert summary['completed_notes']==1 and summary['failed_or_incomplete']==0
    assert summary['recorded_api_tokens_all_attempts']['total_tokens']==180
    assert summary['inference_session_seconds_sum']>=0 and summary['accounting_complete']
    assert 'LEAKAGE_SENTINEL' not in (output/'runtime_cases.json').read_text()
    before=json.loads((output/'config.json').read_text())
    atomic_json(pred,[dict(aid='10_100',output=['I10'],targets=['I10','E78.5']),
                      dict(aid='20_200',output=[],targets=[])])
    assert runner.main()==0 and len(sent)==3
    assert json.loads((output/'config.json').read_text())==before
    report=evaluate(output,tmp_path/'evaluation')
    assert report['complete_inference'] and report['selected_notes']==1
    final=next(r for r in report['results'] if r['unit']=='admission' and r['variant']=='refined')
    assert final['f1_micro']==final['f1_macro']==final['precision']==final['recall']==1
    oldview=tmp_path/'v1';oldview.mkdir()
    oldconfig=deepcopy(before);oldconfig['method']='clh_gold_blind_note_audit_controller_v1'
    oldcases=json.loads((output/'runtime_cases.json').read_text())
    atomic_json(oldview/'config.json',oldconfig);atomic_json(oldview/'runtime_cases.json',oldcases)
    oldrecord=json.loads((output/'records/10_100.json').read_text());oldrecord.pop('record_hash')
    oldrecord.update(final_codes=['I10'],config_hash=digest(oldconfig))
    oldrecord['record_hash']=digest(oldrecord);atomic_json(oldview/'records/10_100.json',oldrecord)
    compared=evaluate(output,tmp_path/'paired_evaluation',v1_view=oldview)
    assert next(r for r in compared['candidate_A_vs_V1'] if r['unit']=='admission')['paired_changes']['corrected_FN']==1
    # Altering source settings cannot reuse saved stages or silently mix versions.
    changed=argv+['--candidate-limit','7'];monkeypatch.setattr(sys,'argv',changed)
    with pytest.raises(Failure,match='changed'):runner.main()


def test_verifier_technical_failure_keeps_baseline_and_remains_incomplete(case,ref,tmp_path,monkeypatch):
    import clh_refinement_v2a_r1.run as runner
    pred,notes,manifest=write_inputs(tmp_path);output=tmp_path/'run';queue=[audit_wire(case),proposal(),None]
    def handler(request):
        if request.url.path.endswith('/models'):
            return httpx.Response(200,json={'data':[dict(id='qwen38-27b',root=DEFAULTS['expected_model_root'],max_model_len=65536)]})
        if request.url.path.endswith('/tokenize'):return httpx.Response(200,json={'count':50})
        wire=queue.pop(0);return httpx.Response(200,json=raw(wire or {},'length' if wire is None else 'stop'))
    monkeypatch.setattr(runner,'ModelClient',lambda out,settings,h:ModelClient(out,settings,h,
                        httpx.Client(transport=httpx.MockTransport(handler))))
    monkeypatch.setattr(sys,'argv',['run','--output-dir',str(output),'--predictions',str(pred),
        '--notes',str(notes),'--manifest',str(manifest),'--expected-baseline-notes','2'])
    assert runner.main()==1
    record=json.loads((output/'records/10_100.json').read_text())
    assert record['status']=='fallback_after_failure' and record['final_codes']==['I10']
    assert record['changes']==[]
    summary=json.loads((output/'summary.json').read_text())
    assert summary['failed_or_incomplete']==1 and summary['tokens_by_stage']['verifier']['total_tokens']==60


def test_schema_binds_each_code_and_source_reference(case):
    s=verification_schema({'I1':dict(new_codes=['E78.5'])},case)
    assert s['$defs']['Edit_I1']['properties']['new_codes']['required']==['E78.5']
    assert s['$defs']['SourceQuote']['properties']['evidence_ref']['enum']==['N0P0']
    assert 'evidence' in audit_schema(case)['$defs']['EvidenceIssue']['required']


def test_explicit_reference_can_disambiguate_whitespace_quote(case):
    case['notes'][0]['text']='Documented\n hyperlipidemia.'+' gap '*180+'Documented hyperlipidemia.'
    aligned=align_quote(dict(evidence_ref='N0P0',quote='Documented hyperlipidemia.'),case)
    assert aligned['start']==0 and not aligned['relocated']


def test_wrong_code_index_cannot_justify_default_attribute(case,ref):
    _,_,p=normalized_proposal(case,ref);wire=review();ctx=ref.verification_context(['I10','E78.5'])
    wrong=next(k for k in ctx['conventions'] if k.startswith('IDX:I10:'))
    wire['checks']['I1']['new_codes']['E78.5']['convention_refs']=[wrong]
    v=validate_verification(json.dumps(wire),case,p['eligible'],{'I1':ctx})
    assert not v['I1']['accepted']


def test_verifier_deduplicates_official_text_across_issues(case,ref):
    a,_,p=normalized_proposal(case,ref)
    a['issues'].append({**deepcopy(a['issues'][0]),'issue_id':'I2'})
    eligible={**p['eligible'],'I2':{**deepcopy(p['eligible']['I1']),'new_codes':['K21.9']}}
    contexts={iid:ref.verification_context(d['new_codes']) for iid,d in eligible.items()}
    payload=json.loads(verifier_messages(case,a,eligible,contexts,'system')[1]['content'])
    expected=set().union(*(set(c['conventions']) for c in contexts.values()))
    assert set(payload['official_conventions_by_id'])==expected
    assert all('official_reference' not in e for e in payload['edits'].values())
    assert payload['clinical_note_with_evidence_ids'].count(case['notes'][0]['text'])==1


def test_shell_launcher_can_prepare_new_directory_without_inference(tmp_path):
    pred,notes,manifest=write_inputs(tmp_path);output=tmp_path/'offline'
    env={**os.environ,'PREDICTIONS':str(pred),'NOTES':str(notes),'MANIFEST':str(manifest),
         'REFINEMENT_PYTHON':sys.executable}
    result=subprocess.run(['bash',str(ROOT/'run.sh'),'offline',str(output),
        '--expected-baseline-notes','2'],env=env,capture_output=True,text=True)
    assert result.returncode==0,result.stderr+result.stdout
    assert (output/'config.json').exists() and len(list(output.glob('console_offline_*.log')))==1
    summary=json.loads((output/'summary.json').read_text())
    assert summary['sent_attempts']==0 and summary['cohort']['selected_notes']==1


def test_missing_api_usage_is_not_reported_as_successful_accounting(case,tmp_path,monkeypatch):
    import clh_refinement_v2a_r1.run as runner
    pred,notes,manifest=write_inputs(tmp_path);output=tmp_path/'run'
    def handler(request):
        if request.url.path.endswith('/models'):
            return httpx.Response(200,json={'data':[dict(id='qwen38-27b',root=DEFAULTS['expected_model_root'],max_model_len=65536)]})
        if request.url.path.endswith('/tokenize'):return httpx.Response(200,json={'count':50})
        wire=audit_wire(case);wire['issues']=[];response=raw(wire);response.pop('usage')
        return httpx.Response(200,json=response)
    monkeypatch.setattr(runner,'ModelClient',lambda out,settings,h:ModelClient(out,settings,h,
                        httpx.Client(transport=httpx.MockTransport(handler))))
    monkeypatch.setattr(sys,'argv',['run','--output-dir',str(output),'--predictions',str(pred),
        '--notes',str(notes),'--manifest',str(manifest),'--expected-baseline-notes','2'])
    assert runner.main()==1
    summary=json.loads((output/'summary.json').read_text())
    assert summary['completed_notes']==1 and not summary['accounting_complete']
    assert summary['sent_attempts_without_usage']==1


def test_clear_clinical_fact_with_mapping_question_is_sent_to_retrieval(case,ref):
    from clh_refinement.protocol import routed_tools
    wire=audit_wire(case);issue=wire['issues'][0]
    issue.update(recommended_action='review',clinical_support='clear',coding_uncertainty='code_mapping')
    a=validate_audit(json.dumps(wire),case);routed,trace=routing_audit(a)
    result=routed_tools(case,routed,ref,8)
    assert result['I1']['route']=='retrieve_codes' and result['I1']['candidates']
    assert a['issues'][0]['recommended_action']=='review'  # Original model audit retained.
    assert trace['I1']['requested_action']=='review' and trace['I1']['effective_action']=='retrieve_codes'
    assert routed['issues'][0]['certainty']=='clear'


@pytest.mark.parametrize('change,evidence_change',[
    ({'clinical_support':'uncertain'},{}),
    ({'clinical_support':'contradicted'},{}),
    ({'coding_uncertainty':'coding_applicability'},{}),
    ({'coding_uncertainty':'mixed'},{}),
    ({},{'basis':'indirect_only'}),
    ({},{'temporality':'unknown'}),
    ({},{'assertion':'negated'}),
])
def test_mapping_route_does_not_promote_unresolved_clinical_or_applicability_issues(case,ref,change,evidence_change):
    from clh_refinement.protocol import routed_tools
    wire=audit_wire(case);issue=wire['issues'][0]
    issue.update(change);issue['evidence'].update(evidence_change)
    a=validate_audit(json.dumps(wire),case);routed,trace=routing_audit(a)
    assert routed_tools(case,routed,ref,8)['I1']['route']=='retain_or_defer'
    assert trace['I1']['effective_action']=='review'


def test_unverified_auditor_code_guesses_do_not_reach_controller_or_verifier(case,ref):
    from clh_refinement.protocol import controller_messages,routed_tools
    wire=audit_wire(case);issue=wire['issues'][0]
    issue['reason']='UNVERIFIED_CODE_GUESS: Z99.9'
    issue['evidence']['coding_uncertainties']=['UNVERIFIED_CODE_GUESS: Z99.9']
    a=validate_audit(json.dumps(wire),case);routed,_=routing_audit(a)
    ts=routed_tools(case,routed,ref,8)
    text=json.dumps(controller_messages(case,routed,ts,'system'))
    assert 'UNVERIFIED_CODE_GUESS' not in text
    assert 'UNVERIFIED_CODE_GUESS' in json.dumps(a)
    assert set(routed['issues'][0]['evidence']['coding_uncertainties'])=={'code_mapping'}


def test_issue_schema_has_two_axes_instead_of_global_certainty(case):
    properties=audit_schema(case)['$defs']['EvidenceIssue']['properties']
    assert 'clinical_support' in properties and 'coding_uncertainty' in properties
    assert 'certainty' not in properties


def test_uncertain_diagnosis_can_reach_official_review_only_in_discharge_scope(case,ref):
    from clh_refinement.protocol import routed_tools
    wire=audit_wire(case);wire['issues'][0]['evidence']['assertion']='uncertain'
    a=validate_audit(json.dumps(wire),case)
    scoped,_=routing_audit(a,case)
    assert routed_tools(case,scoped,ref,8)['I1']['route']=='retrieve_codes'
    case['notes'][0]['note_type']='Physician progress note'
    other,_=routing_audit(a,case)
    assert routed_tools(case,other,ref,8)['I1']['route']=='retain_or_defer'
    # This dispatch does not bypass the stricter final Verifier convention checks.

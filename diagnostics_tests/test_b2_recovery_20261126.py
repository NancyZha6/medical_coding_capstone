"""Synthetic length recovery, checkpoint, and accounting tests."""
import json

import httpx
import pytest

import clh_b2_recovery_20261126 as recovery
from clh_refinement.data import Failure, atomic_json
from clh_refinement.client import usage_summary
from clh_refinement_b_20261126.study import V1_DEFAULTS
from clh_refinement_b_20261126.tests.test_experiments import (
    case, ref, decision, valid_check, audit, folder, mock_api)


def api(queue, requests):
    standard=mock_api([],requests)
    def handler(request):
        if not request.url.path.endswith('/chat/completions'):
            return standard(request)
        body=json.loads(request.content);requests.append(body)
        item=queue.pop(0)
        reason='length' if item=='length' else 'stop'
        text='{' if item=='length' else json.dumps(item)
        return httpx.Response(200,json={'choices':[{'finish_reason':reason,'message':{'content':text}}],
            'usage':dict(prompt_tokens=100,completion_tokens=20,total_tokens=120)})
    return handler


def client(tmp_path, queue, requests):
    folder(tmp_path)
    settings={**V1_DEFAULTS, 'initial_output_tokens':16384,'max_output_tokens':32768,'max_attempts':2}
    return recovery.RecoveryClient(tmp_path,settings,'frozen',httpx.Client(transport=httpx.MockTransport(api(queue,requests))))


def test_length_increases_budget_and_resume_reuses_validated_response(case,ref,tmp_path):
    edits={'I1':decision()};units,ctx,_=recovery.evidence.context_and_schema(case,edits,ref)
    wire=valid_check(case,edits,units,ctx);requests=[]
    c=client(tmp_path,['length',wire],requests)
    result=recovery.audit_batches(case,edits,ref,c)
    assert result['I1']['accepted']
    assert [r['max_tokens'] for r in requests]==[16384,32768]
    assert all(r['chat_template_kwargs']=={'enable_thinking':False} for r in requests)
    assert recovery.audit_batches(case,edits,ref,c)==result and len(requests)==2
    assert usage_summary(tmp_path)['recorded_api_tokens_all_attempts']['total_tokens']==240
    c.close()


def test_length_at_cap_splits_issues_without_changing_schema_or_note(case,ref,tmp_path):
    edits={'I1':decision(),'I2':decision()};requests=[];wires=[]
    for key in edits:
        part={key:edits[key]};units,ctx,_=recovery.evidence.context_and_schema(case,part,ref)
        wires.append(valid_check(case,part,units,ctx))
    c=client(tmp_path,['length','length',*wires],requests)
    result=recovery.audit_batches(case,edits,ref,c)
    assert set(result)==set(edits) and len(requests)==4
    payloads=[json.loads(r['messages'][1]['content']) for r in requests]
    assert all(p['clinical_note_with_unit_ids']==payloads[0]['clinical_note_with_unit_ids'] for p in payloads)
    assert recovery.audit_batches(case,edits,ref,c)==result and len(requests)==4
    c.close()


def test_single_issue_exhaustion_remains_failure_not_empty_success(case,ref,tmp_path):
    c=client(tmp_path,['length','length'],[])
    with pytest.raises(Failure) as exc:
        recovery.audit_batches(case,{'I1':decision()},ref,c)
    assert exc.value.kind=='truncated'
    c.close()


def test_no_duplicate_unknown_request(tmp_path):
    c=client(tmp_path,[],[])
    atomic_json(tmp_path/'attempts/x_evidence_root_old.json',{'status':'in_flight'})
    with pytest.raises(Failure) as exc:
        c.call('x','evidence_root',lambda _:[],{},lambda _:None)
    assert exc.value.kind=='ambiguous_request'
    c.close()


def test_successful_original_record_cannot_be_overlaid(tmp_path,case):
    original={case['aid']:{'status':'ok','final_codes':['I10'],'record_hash':'original'}}
    config={'eligible_aids':[]}
    atomic_json(tmp_path/'records'/f"{case['aid']}.json",{'status':'ok','final_codes':['E78.5']})
    result=recovery.combined_records(tmp_path,config,{case['aid']:case},original)
    assert result==original


def test_recovered_note_uses_b1_and_never_calls_controller(case,ref,tmp_path):
    from clh_refinement_b_20261126.pipeline import b1, Client
    from clh_refinement_b_20261126.study import V1_DEFAULTS,PROJECT
    folder(tmp_path/'b1');requests=[]
    c1=Client(tmp_path/'b1',V1_DEFAULTS,'b1',httpx.Client(transport=httpx.MockTransport(mock_api([{'decisions':{'I1':decision()}}],requests))))
    upstream=b1(case,audit(),ref,c1,(PROJECT/'clh_refinement/prompts/controller.txt').read_text())
    upstream['record_hash']='b1';edits={'I1':decision()}
    units,ctx,_=recovery.evidence.context_and_schema(case,edits,ref)
    r=[];c2=client(tmp_path/'b2',[valid_check(case,edits,units,ctx)],r)
    result=recovery.recover_note(case,upstream,ref,c2,True)
    assert result['status']=='ok' and 'E78.5' in result['final_codes']
    assert len(r)==1 and r[0]['max_tokens']==32768
    assert 'You audit only proposed' in r[0]['messages'][0]['content']
    c1.close();c2.close()


def test_costs_include_old_failed_attempts_once_and_exclude_idle_gap(case,tmp_path):
    study=tmp_path/'original';output=tmp_path/'recovery';folder(output)
    for path,factor,status in [(study/'b1',1,'ok'),(study/'b2',2,'truncated'),(output,3,'ok')]:
        atomic_json(path/'attempts/a.json',{'status':status,'stage':'evidence','inference_sent':True,
            'usage':dict(prompt_tokens=100*factor,completion_tokens=20*factor,total_tokens=120*factor)})
    atomic_json(study/'shared_audit_cost.json',{'tokens_all_original_audit_attempts':
        dict(prompt_tokens=400,completion_tokens=80,total_tokens=480)})
    atomic_json(study/'b2/sessions/a.json',{'finished_utc':'earlier','wall_seconds':11})
    atomic_json(output/'sessions/a.json',{'finished_utc':'later','wall_seconds':6})
    original={case['aid']:{'status':'ok','final_codes':['I10']}}
    config={'eligible_aids':[],'preserved_successes':1}
    data=recovery.summary(study,output,config,{case['aid']:case},original)
    assert data['b2_original_plus_recovery_tokens']['total_tokens']==600
    assert data['development_study_new_tokens']['total_tokens']==720
    assert data['b2_attributable_tokens']['total_tokens']==1200
    assert data['b2_original_plus_recovery_worker_seconds']==17
    assert data['completed_notes']==1 and data['failed_or_incomplete']==0

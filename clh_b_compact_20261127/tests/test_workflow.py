"""Gold isolation, streaming, strict server configuration and evaluation gates."""
import argparse
from copy import deepcopy
import csv
import json

import httpx
import pytest

from clh_refinement.data import Failure,atomic_json,digest
from clh_refinement_b_20261126.tests.test_experiments import case,ref,audit,decision,valid_check
from clh_refinement_b_20261126 import evidence
from clh_b_compact_20261127 import common,study,development,evaluation
from clh_b_compact_20261127.workflow import validate_gate


@pytest.mark.parametrize('config',[{}, {'backend':'auto','disable_any_whitespace':True},
    {'backend':'xgrammar','disable_any_whitespace':False}])
def test_noncompact_server_rejected(config):
    with pytest.raises(Failure) as exc:common.assert_compact({'vllm_config':{'structured_outputs_config':config}})
    assert exc.value.kind=='server_format'


def test_compact_server_accepted():
    config={'backend':'xgrammar','disable_any_whitespace':True}
    assert common.assert_compact({'vllm_config':{'structured_outputs_config':config}})==config


def test_connect_checks_effective_server_configuration_before_generation(tmp_path):
    calls=[]
    def handler(request):
        calls.append(request.url.path)
        if request.url.path.endswith('/models'):
            return httpx.Response(200,json={'data':[{'id':'qwen38-27b',
                'root':study.V1_DEFAULTS['expected_model_root'],'max_model_len':65536}]})
        return httpx.Response(200,json={'vllm_config':{'structured_outputs_config':{
            'backend':'xgrammar','disable_any_whitespace':False}}})
    client=common.CompactClient(tmp_path,study.V1_DEFAULTS,'frozen',
        httpx.Client(transport=httpx.MockTransport(handler)))
    with pytest.raises(Failure) as exc:client.connect()
    assert exc.value.kind=='server_format' and '/chat/completions' not in calls
    client.close()


def mock_server(queue,requests):
    def handler(request):
        path=request.url.path
        if path.endswith('/models'):
            return httpx.Response(200,json={'data':[{'id':'qwen38-27b',
                'root':study.V1_DEFAULTS['expected_model_root'],'max_model_len':65536}]})
        if path=='/server_info':
            return httpx.Response(200,json={'vllm_config':{'structured_outputs_config':{
                'backend':'xgrammar','disable_any_whitespace':True}}})
        if path=='/metrics':
            return httpx.Response(200,text='vllm:num_requests_running 0\nvllm:num_requests_waiting 0\n')
        if path=='/tokenize':return httpx.Response(200,json={'count':100})
        requests.append(json.loads(request.content))
        return httpx.Response(200,json={'choices':[{'finish_reason':'stop','message':{'content':json.dumps(queue.pop(0))}}],
            'usage':{'prompt_tokens':100,'completion_tokens':20,'total_tokens':120}})
    return handler


def test_validation_gold_blind_preparation_and_streamed_workers(tmp_path,monkeypatch,case,ref):
    case['split']='validation'
    predictions=tmp_path/'input/predictions.json';notes=tmp_path/'input/notes.jsonl';manifest=tmp_path/'input/manifest.csv'
    atomic_json(predictions,[{'aid':case['aid'],'output':['I10'],'targets':['I10']}])
    notes.write_text(json.dumps({'hadm_id':case['hadm_id'],'note_id':case['note_id'],
        'note_type':'Discharge summary','text':case['notes'][0]['text']})+'\n')
    with manifest.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['aid','note_id','hadm_id','subject_id','split']);w.writeheader()
        w.writerow({k:case[k] for k in w.fieldnames})
    prompts={k:(study.PROJECT/'clh_refinement/prompts'/f'{k}.txt').read_text() for k in ('auditor','controller')}
    source={'generation':dict(temperature=0,top_p=1,seed=1,enable_thinking=False),
        'prompt_hash':digest(prompts),'settings':study.V1_DEFAULTS}
    ledger=tmp_path/'ledger';atomic_json(ledger/'config.json',source)
    atomic_json(ledger/'attempts/a.json',{'aid':case['aid'],'stage':'audit','inference_sent':True,'status':'ok',
        'usage':{'prompt_tokens':100,'completion_tokens':20,'total_tokens':120},'elapsed_seconds':1})
    view=tmp_path/'view';old={'method':'clh_refinement_combined_format_only_evaluation_view_v1',
        'settings':{'split':'validation'},'base_config_hash':digest(source),'official_reference':ref.manifest}
    atomic_json(view/'config.json',old);atomic_json(view/'runtime_cases.json',{case['aid']:case})
    record={'status':'ok','audit':audit(),'config_hash':digest(old),'input_hash':digest(case)}
    record['record_hash']=digest(record);atomic_json(view/'records'/f"{case['aid']}.json",record)
    monkeypatch.setattr(study,'release',lambda:{'sources':{'synthetic':'source'}})
    monkeypatch.setattr(study,'EXPECTED_COHORT',(1,1,1))
    monkeypatch.setattr(study,'V1_DEFAULTS',{**study.V1_DEFAULTS,'expected_baseline_notes':1})
    monkeypatch.setattr(study,'BASELINE_HASH',digest(study.prediction_projection(predictions)))
    monkeypatch.setattr(study,'MANIFEST_HASH',study.sha(manifest))
    args=argparse.Namespace(predictions=predictions,notes=notes,manifest=manifest,audit_view=view,
        audit_ledgers=[ledger],study_dir=tmp_path/'first',all_notes=True,
        b1_url='http://localhost:6546/v1',b2_url='http://localhost:6547/v1')
    study.prepare_study(args);first=json.loads((args.study_dir/'config.json').read_text())
    atomic_json(predictions,[{'aid':case['aid'],'output':['I10'],'targets':{'UNREAD_GOLD':True}}])
    args.study_dir=tmp_path/'second';study.prepare_study(args)
    assert json.loads((args.study_dir/'config.json').read_text())==first
    cases=json.loads((args.study_dir/'runtime_cases.json').read_text())
    assert not any({'gold','targets','differences'}&set(c) for c in cases.values())
    requests=[];units,ctx,_=evidence.context_and_schema(case,{'I1':decision()},ref)
    checks=valid_check(case,{'I1':decision()},units,ctx)
    def factory(cls,queue):
        def make(folder,settings,config_hash):
            return cls(folder,settings,config_hash,httpx.Client(transport=httpx.MockTransport(mock_server(queue.copy(),requests))))
        return make
    monkeypatch.setattr(study,'B1Client',factory(common.B1Client,[{'decisions':{'I1':decision()}}]))
    monkeypatch.setattr(study,'CompactClient',factory(common.CompactClient,[checks]))
    def produce(seconds):
        assert seconds==1
        assert study.worker(argparse.Namespace(study_dir=args.study_dir,variant='b1',follow=False))==0
    monkeypatch.setattr(study.time,'sleep',produce)
    assert study.worker(argparse.Namespace(study_dir=args.study_dir,variant='b2',follow=True))==0
    assert len(requests)==2 and all(r['chat_template_kwargs']=={'enable_thinking':False} for r in requests)
    assert all('whitespace_pattern' not in r['structured_outputs'] for r in requests)
    assert study.worker(argparse.Namespace(study_dir=args.study_dir,variant='b2',follow=True))==0
    assert len(requests)==2


def test_gate_requires_complete_development_but_does_not_select_on_scores():
    rows=[{'unit':'admission','variant':v,'f1_micro':0} for v in ('b1','b2')]
    report={'complete_inference':True,'selected_notes':355,'selected_admissions':183,'results':rows}
    validate_gate(report)
    for patch in ({'complete_inference':False},{'selected_notes':354},{'results':rows[:1]}):
        with pytest.raises(Failure):validate_gate({**report,**patch})


def test_interrupted_historical_usage_is_unknown_not_zero_and_does_not_hide_success(tmp_path,case):
    root=tmp_path/'new';original=tmp_path/'study';previous=tmp_path/'previous';aborted=tmp_path/'aborted'
    for path in (root,original/'b1',original/'b2',previous):
        atomic_json(path/'attempts/a.json',{'status':'ok','stage':'evidence','inference_sent':True,
            'usage':{'prompt_tokens':100,'completion_tokens':20,'total_tokens':120}})
    atomic_json(aborted/'attempts/a.json',{'status':'in_flight','stage':'evidence','inference_sent':True,'usage':None})
    atomic_json(original/'shared_audit_cost.json',{'tokens_all_original_audit_attempts':
        {'prompt_tokens':100,'completion_tokens':20,'total_tokens':120}})
    (root/'records').mkdir();(root/'sessions').mkdir()
    config={'study':str(original),'previous':str(previous),'cost_only_runs':[str(aborted)],
        'eligible_aids':[],'preserved_successes':1}
    data,_=development.summarize(root,config,{case['aid']:case},{case['aid']:{'status':'ok','final_codes':['I10']}})
    assert data['completed_notes']==1 and data['failed_or_incomplete']==0
    assert data['all_cost_accounting_complete'] is False
    assert data['cost_ledgers'][str(aborted)]['sent_attempts_without_usage']==1
    assert data['actual_new_development_recorded_tokens']['total_tokens']==480


def test_cli_refuses_test_split():
    import subprocess,sys
    result=subprocess.run([sys.executable,'-m','clh_b_compact_20261127.study','prepare',
        '--study-dir','/unused','--split','test'],capture_output=True,text=True)
    assert result.returncode==2 and 'unrecognized arguments' in result.stderr


def test_evaluation_uses_complete_matched_cohort_and_four_metrics(tmp_path,monkeypatch,case,ref):
    cases={case['aid']:case};view=tmp_path/'v1'
    atomic_json(view/'config.json',{'settings':{'predictions':'unused','manifest':'unused'}})
    atomic_json(view/'runtime_cases.json',cases)
    prev={**{k:case[k] for k in ('aid','note_id','hadm_id','subject_id','split')},
        'status':'ok','baseline':['I10'],'validity':['I10'],'refined':['I10','E78.5'],'gold':['I10','E78.5']}
    monkeypatch.setattr(evaluation,'load_evaluation',lambda *a:([prev],{},0))
    monkeypatch.setattr(evaluation,'Retriever',lambda:ref)
    b1={case['aid']:{'status':'ok','final_codes':['I10','E78.5']}}
    report=evaluation.evaluate(cases,b1,b1,view,{'unknown_historical_cost':True},tmp_path/'evaluation')
    by={r['variant']:r for r in report['results'] if r['unit']=='admission'}
    assert by['baseline']['f1_micro']==pytest.approx(2/3)
    assert all(by['b2'][k]==1 for k in ('f1_micro','f1_macro','precision','recall'))
    assert report['complete_inference']
    bad={case['aid']:{'status':'fallback_after_failure','final_codes':['I10']}}
    with pytest.raises(Failure):evaluation.evaluate(cases,b1,bad,view,{},tmp_path/'bad')

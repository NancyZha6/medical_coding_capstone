"""Synthetic invariants and mocked streaming; no live inference or gold-guided rules."""
from copy import deepcopy
import argparse
import csv
import json
from pathlib import Path
import sys

import httpx
import pytest

from clh_refinement.data import Failure, atomic_json, digest
from clh_refinement.client import usage_summary
from clh_refinement_v2a_r1.reference import canonical_codes
from clh_refinement_b_20261126 import evidence, study
from clh_refinement_b_20261126.retrieval import Retriever, words
from clh_refinement_b_20261126.pipeline import Client, b1, b2


@pytest.fixture(scope='module')
def ref():return Retriever()


@pytest.fixture
def case():return dict(aid='10_100',note_id='100',hadm_id='10',subject_id='1',split='development',
    predicted_codes=['I10'],notes=[dict(note_id='100',note_type='Discharge summary',
    text='Hypertension is documented.\nHyperlipidemia is documented.\n')])


def audit():return dict(coverage={'I10':dict(status='supported',evidence_refs=['N0P0'],reason='Documented')},
    text_review_summary='Reviewed complete note',issues=[dict(issue_id='I1',issue_type='E01',affected_codes=[],
    clinical_concept='Hyperlipidemia',evidence_refs=['N0P0'],reason='Documented condition',
    recommended_action='retrieve_codes',certainty='clear')])


def decision(new='E78.5',action='add',old=None):return dict(action=action,old_codes=old or [],new_codes=[new],
    evidence_refs=['N0P0'],rule_refs=[],certainty='clear',reason='Documented diagnosis')


def valid_check(case,edits,units,contexts):
    out={}
    for iid,d in edits.items():
        codes={}
        for c in d['new_codes']:
            desc=next(x['description'] for x in contexts[iid]['code_checks'] if x['original_code']==c)
            codes[c]=dict(status='supported',basis='diagnosis_statement',assertion='affirmed',temporality='current',
                experiencer='patient',at_discharge=True,source_units=['U1'],
                facts={k:dict(status='explicit',source_units=['U1'],convention_refs=[]) for k in evidence.dimensions(desc)},reason='Documented')
        out[iid]=dict(status='supported',whole_note_reviewed=True,contradictions_checked=True,new_codes=codes,
            removal_status='justified' if d['old_codes'] else 'not_requested',
            removal_basis='documented_specificity' if d['old_codes'] else 'not_requested',
            removal_units=['U0'] if d['old_codes'] else [],removal_rule_refs=[],reason='Reviewed')
    return {'checks':out}


def test_preserve_critical_numeric_tokens():
    assert words('type 1 diabetes')!=words('type 2 diabetes')
    assert 'stage_3' in words('chronic kidney disease stage 3')
    assert 'stage_4' not in words('chronic kidney disease stage 3')


@pytest.mark.parametrize('query,expected',[('COPD','J44.9'),('Hypertension','I10'),
    ('Diabetes Mellitus','E11.9'),('Type 1 diabetes mellitus','E10.9'),('Type 2 diabetes mellitus','E11.9'),
    ('atrial fibrillation','I48.91')])
def test_official_mainterms_and_aliases(query,expected,ref):
    rows=ref.retrieve(query,[],8)
    assert rows[0]['code']==expected and len(rows)<=8
    assert all(x['status']=='valid' for x in ref.checks([r['code'] for r in rows]))


def test_picc_candidates_are_not_rollerskate_and_encounters_are_diverse(ref):
    rows=ref.retrieve('PICC line complication',[],8)
    assert 'T80.219A' in {r['code'] for r in rows}
    assert not any('roller' in r['description'].lower() for r in rows)
    assert len({r['code'] for r in rows})==len(rows)
    assert all(not r['code'].startswith('E10') for r in ref.retrieve('Type 2 diabetes mellitus',[],8))


def test_immutable_source_units_preserve_complete_note_and_avoid_quote_generation(case,ref):
    case['notes'][0]['text']='Exact phrase.\n\n'+'x'*900+'\n'
    units=evidence.source_units(case)
    assert ''.join(v['quote'] for v in units.values())==case['notes'][0]['text']
    for v in units.values():assert case['notes'][0]['text'][v['start']:v['end']]==v['quote']
    _,_,schema=evidence.context_and_schema(case,{'I1':decision()},ref)
    assert '"quote"' not in json.dumps(schema)


def test_supported_edit_passes_without_optional_unspecified_attributes(case,ref):
    edits={'I1':decision()};units,ctx,schema=evidence.context_and_schema(case,edits,ref)
    wire=valid_check(case,edits,units,ctx)
    assert evidence.validate(json.dumps(wire),edits,units,ctx,schema)['I1']['accepted']
    assert list(wire['checks']['I1']['new_codes']['E78.5']['facts'])==['clinical_concept']


def test_uncertain_diagnosis_requires_the_inpatient_discharge_scope(case,ref):
    edits={'I1':decision()}
    for note_type,accepted in [('Discharge summary',True),('Nursing',False)]:
        case['notes'][0]['note_type']=note_type
        units,ctx,schema=evidence.context_and_schema(case,edits,ref)
        assert 'CTX:inpatient_uncertain' in ctx['I1']['conventions']
        wire=valid_check(case,edits,units,ctx)
        code=wire['checks']['I1']['new_codes']['E78.5']
        code.update(basis='inpatient_discharge_uncertainty',assertion='uncertain')
        code['facts']['clinical_concept']['convention_refs']=['CTX:inpatient_uncertain']
        assert evidence.validate(json.dumps(wire),edits,units,ctx,schema)['I1']['accepted']==accepted


def test_rule_id_for_another_code_is_not_accepted(case,ref):
    edits={'I1':decision('E11.9')};units,ctx,schema=evidence.context_and_schema(case,edits,ref)
    wire=valid_check(case,edits,units,ctx)
    ctx['I1']['conventions']['IDX:I10:0']={'kind':'alphabetic_index','owner':'I10','text':'Hypertension'}
    # Even if the API response bypassed its enum, semantic ownership still blocks it.
    wire['checks']['I1']['new_codes']['E11.9']['facts']['diabetes_type'].update(
        status='official_default',source_units=[],convention_refs=['IDX:I10:0'])
    with pytest.raises(Failure):evidence.validate(json.dumps(wire),edits,units,ctx,schema)


@pytest.mark.parametrize('change',['false_string','indirect','unknown_unit','invented_convention','missing_fact'])
def test_evidence_cannot_bypass_required_types_provenance_or_clinical_support(case,ref,change):
    edits={'I1':decision()};units,ctx,schema=evidence.context_and_schema(case,edits,ref)
    wire=valid_check(case,edits,units,ctx);code=wire['checks']['I1']['new_codes']['E78.5']
    if change=='false_string':wire['checks']['I1']['whole_note_reviewed']='true'
    elif change=='indirect':code['basis']='indirect_only'
    elif change=='unknown_unit':code['source_units']=['MADE_UP']
    elif change=='invented_convention':code['facts']['clinical_concept']['convention_refs']=['FAKE_RULE']
    else:code['facts']={}
    try:result=evidence.validate(json.dumps(wire),edits,units,ctx,schema)
    except Failure:return
    assert not result['I1']['accepted']


def test_hypothetical_causality_and_anatomy_mismatch_do_not_pass(case,ref):
    for code,text in [('K59.03','Use senna because oxycodone can cause constipation.\n'),
                      ('M54.59','Tender over right mid-back.\n')]:
        case['notes'][0]['text']='Existing condition.\n'+text
        edits={'I1':decision(code)};units,ctx,schema=evidence.context_and_schema(case,edits,ref)
        wire=valid_check(case,edits,units,ctx)
        result=evidence.validate(json.dumps(wire),edits,units,ctx,schema)
        assert not result['I1']['accepted']


def test_rejected_replacement_preserves_original_and_cannot_enable_unchecked_edits(case,ref):
    a=audit();a['issues'][0].update(issue_type='E05',affected_codes=['I10'])
    from clh_refinement.protocol import routed_tools
    tools=routed_tools(case,a,ref,8)
    ds={'I1':decision('I15.9','replace',['I10'])}
    final,_=evidence.commit(case,a,tools,ds,{'I1':{'accepted':False,'rejection_reason':'Unsupported causal subtype'}},ref)
    assert final==['I10']
    final,_=evidence.commit(case,a,tools,ds,{},ref)
    assert final==['I10']


def mock_api(queue,requests):
    def send(request):
        if request.url.path.endswith('/models'):
            return httpx.Response(200,json={'data':[dict(id='qwen38-27b',root=study.V1_DEFAULTS['expected_model_root'],max_model_len=65536)]})
        if request.url.path.endswith('/tokenize'):return httpx.Response(200,json={'count':100})
        body=json.loads(request.content);requests.append(body)
        content=queue.pop(0)(body) if callable(queue[0]) else queue.pop(0)
        return httpx.Response(200,json={'choices':[{'finish_reason':'stop','message':{'content':json.dumps(content)}}],
            'usage':dict(prompt_tokens=100,completion_tokens=20,total_tokens=120)})
    return send


def folder(path):
    for x in ('stages','attempts','records','sessions'):(path/x).mkdir(parents=True,exist_ok=True)


def test_b1_b2_share_controller_exactly_once_and_resume_evidence_once(case,ref,tmp_path):
    requests=[];folder(tmp_path/'b1');folder(tmp_path/'b2')
    settings=deepcopy(study.V1_DEFAULTS)
    c1=Client(tmp_path/'b1',settings,'b1',httpx.Client(transport=httpx.MockTransport(mock_api([{'decisions':{'I1':decision()}}],requests))))
    prompt=(study.PROJECT/'clh_refinement/prompts/controller.txt').read_text()
    upstream=b1(case,audit(),ref,c1,prompt)
    upstream['record_hash']='upstream-hash'
    assert upstream['final_codes']==['E78.5','I10'] and len(requests)==1
    edits={'I1':decision()};units,ctx,schema=evidence.context_and_schema(case,edits,ref)
    c2=Client(tmp_path/'b2',settings,'b2',httpx.Client(transport=httpx.MockTransport(mock_api([valid_check(case,edits,units,ctx)],requests))))
    final=b2(case,upstream,ref,c2)
    assert final['final_codes']==upstream['final_codes'] and final['upstream_b1_record_hash']=='upstream-hash'
    again=b2(case,upstream,ref,c2)
    assert again['final_codes']==final['final_codes'] and len(requests)==2
    assert usage_summary(tmp_path/'b1')['recorded_api_tokens_all_attempts']['total_tokens']==120
    assert usage_summary(tmp_path/'b2')['recorded_api_tokens_all_attempts']['total_tokens']==120
    assert all(r['chat_template_kwargs']=={'enable_thinking':False} and r['temperature']==0 for r in requests)
    c1.close();c2.close()


def test_prior_evidence_failure_cannot_receive_another_budget(tmp_path):
    folder(tmp_path)
    atomic_json(tmp_path/'attempts/10_100_evidence_old.json',{'status':'response_schema'})
    client=Client(tmp_path,study.V1_DEFAULTS,'x')
    with pytest.raises(Failure) as exc:client.call('10_100','evidence',lambda _:[],{},lambda _:None)
    assert exc.value.kind=='evidence_attempt_exhausted'
    client.close()


def test_validated_response_without_stage_pointer_is_not_generated_twice(tmp_path):
    folder(tmp_path)
    atomic_json(tmp_path/'attempts/10_100_controller_old.json',{'status':'ok'})
    client=Client(tmp_path,study.V1_DEFAULTS,'x')
    with pytest.raises(Failure) as exc:client.call('10_100','controller',lambda _:[],{},lambda _:None)
    assert exc.value.kind=='invalid_checkpoint'
    client.close()


def test_cli_refuses_test_and_validation_splits():
    import subprocess
    for split in ('test','validation'):
        result=subprocess.run([sys.executable,'-m','clh_refinement_b_20261126.study','prepare',
            '--study-dir','/unused','--split',split],capture_output=True,text=True,cwd=study.PROJECT)
        assert result.returncode==2 and 'unrecognized arguments' in result.stderr


def test_audit_cache_projection_and_historical_usage_are_gold_blind(tmp_path,monkeypatch,case,ref):
    predictions=tmp_path/'input/predictions.json';manifest=tmp_path/'input/manifest.csv';notes=tmp_path/'input/notes.jsonl'
    atomic_json(predictions,[{'aid':case['aid'],'output':['I10'],'targets':['I10']}])
    with manifest.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['aid','note_id','hadm_id','subject_id','split']);w.writeheader();w.writerow({k:case[k] for k in w.fieldnames})
    notes.write_text(json.dumps(dict(hadm_id='10',note_id='100',note_type='Discharge summary',text=case['notes'][0]['text']))+'\n')
    prompts={k:(study.PROJECT/'clh_refinement/prompts'/f'{k}.txt').read_text() for k in ('auditor','controller')}
    source_config={'generation':dict(temperature=0,top_p=1,seed=1,enable_thinking=False),
        'prompt_hash':digest(prompts),'settings':study.V1_DEFAULTS}
    ledger=tmp_path/'ledger';atomic_json(ledger/'config.json',source_config)
    atomic_json(ledger/'attempts/a.json',{'stage':'audit','aid':case['aid'],'inference_sent':True,
        'status':'ok','usage':dict(prompt_tokens=100,completion_tokens=20,total_tokens=120),'elapsed_seconds':5})
    source_case={**case};old={'method':'clh_refinement_combined_format_only_evaluation_view_v1',
        'settings':{'split':'development'},'base_config_hash':digest(source_config),'official_reference':ref.manifest}
    view=tmp_path/'view';atomic_json(view/'config.json',old);atomic_json(view/'runtime_cases.json',{case['aid']:source_case})
    record={'status':'ok','audit':audit(),'final_codes':['NO_RUNTIME_ACCESS_TO_FINAL'],
        'config_hash':digest(old),'input_hash':digest(source_case)}
    record['record_hash']=digest(record);atomic_json(view/'records'/f"{case['aid']}.json",record)
    monkeypatch.setattr(study,'release',lambda:{'sources':{'synthetic':'hash'}})
    monkeypatch.setattr(study,'BASELINE_HASH',digest(study.prediction_projection(predictions)))
    monkeypatch.setattr(study,'MANIFEST_HASH',study.sha(manifest))
    monkeypatch.setattr(study,'V1_DEFAULTS',{**study.V1_DEFAULTS,'expected_baseline_notes':1})
    args=argparse.Namespace(predictions=predictions,manifest=manifest,notes=notes,audit_view=view,
        audit_ledgers=[ledger],study_dir=tmp_path/'study1',all_notes=False,b1_url='http://localhost:6546/v1',b2_url='http://localhost:6547/v1')
    study.prepare_study(args)
    one=json.loads((args.study_dir/'config.json').read_text())
    atomic_json(predictions,[{'aid':case['aid'],'output':['I10'],'targets':{'MALFORMED_GOLD':True}}])
    args.study_dir=tmp_path/'study2';study.prepare_study(args)
    two=json.loads((args.study_dir/'config.json').read_text())
    assert one==two
    assert 'NO_RUNTIME_ACCESS_TO_FINAL' not in (args.study_dir/'audit_cache.json').read_text()
    assert json.loads((args.study_dir/'shared_audit_cost.json').read_text())['tokens_all_original_audit_attempts']['total_tokens']==120


def test_study_workers_share_costs_and_do_not_regenerate_completed_notes(tmp_path,monkeypatch,case,ref):
    # Build a fully projected immutable study directly; no live source/server access.
    monkeypatch.setattr(study,'release',lambda:{'sources':{'synthetic':'hash'}})
    root=tmp_path/'study';root.mkdir();settings=deepcopy(study.V1_DEFAULTS)
    shared={'tokens_all_original_audit_attempts':dict(prompt_tokens=100,completion_tokens=20,total_tokens=120),
            'recorded_audit_request_seconds':4,'recorded_attempts':1}
    provenance={case['aid']:{'source_record_hash':'original'}}
    prompts={'auditor':'unchanged','controller':(study.PROJECT/'clh_refinement/prompts/controller.txt').read_text(),
             'evidence':evidence.SYSTEM}
    cache={case['aid']:audit()};cases={case['aid']:case}
    config={'method':study.METHOD,'settings':settings,'cohort':{'selected_notes':1},'aids':[case['aid']],
        'input_hashes':{case['aid']:digest(case)},'audits_hash':digest(cache),'audit_cost_hash':digest(shared),
        'audit_provenance_hash':digest(provenance),'prompt_hash':digest(prompts),'sources':{'synthetic':'hash'},
        'endpoints':{'b1':'http://127.0.0.1:6546/v1','b2':'http://127.0.0.1:6547/v1'}}
    for name,value in [('config.json',config),('runtime_cases.json',cases),('audit_cache.json',cache),
                       ('audit_provenance.json',provenance),('shared_audit_cost.json',shared)]:atomic_json(root/name,value)
    for k,v in prompts.items():(root/f'{k}_prompt.txt').write_text(v)
    for branch in ('b1','b2'):
        folder(root/branch)
        bc={**config,'method':study.METHOD+'_'+branch,'branch':branch,
            'settings':{**settings,'base_url':config['endpoints'][branch]}}
        atomic_json(root/branch/'config.json',bc);atomic_json(root/branch/'runtime_cases.json',cases)
    requests=[];actual=Client
    units,ctx,schema=evidence.context_and_schema(case,{'I1':decision()},ref)
    def factory(output,settings,config_hash):
        queue=[{'decisions':{'I1':decision()}}] if str(output).endswith('b1') else [valid_check(case,{'I1':decision()},units,ctx)]
        return actual(output,settings,config_hash,httpx.Client(transport=httpx.MockTransport(mock_api(queue,requests))))
    monkeypatch.setattr(study,'Client',factory)
    # Start B2 before B1: it must wait without generating another Controller.
    def produce_after_wait(seconds):
        assert seconds==1
        assert study.worker(argparse.Namespace(study_dir=root,variant='b1',follow=False))==0
    monkeypatch.setattr(study.time,'sleep',produce_after_wait)
    args=argparse.Namespace(study_dir=root,variant='b2',follow=True)
    assert study.worker(args)==0
    s1=json.loads((root/'b1/summary.json').read_text());s2=json.loads((root/'b2/summary.json').read_text())
    assert s1['new_api_tokens_all_attempts']['total_tokens']==120
    assert s2['new_api_tokens_all_attempts']['total_tokens']==120
    assert s1['attributable_refinement_tokens']['total_tokens']==240
    assert s2['attributable_refinement_tokens']['total_tokens']==360
    assert study.worker(args)==0 and len(requests)==2


def test_separate_evaluation_matches_notes_gold_and_costs(tmp_path,monkeypatch,case,ref):
    from clh_refinement_b_20261126 import evaluate as ev
    root=tmp_path/'study';root.mkdir();view=tmp_path/'v1';r1=tmp_path/'r1evaluation';r1base=tmp_path/'r1base'
    config={'method':study.METHOD,'audit_view':str(view),'cohort':{'selected_notes':1},'settings':{'all_notes':False}}
    cases={case['aid']:case}
    atomic_json(view/'config.json',{'settings':{'predictions':'unused','manifest':'unused'}})
    atomic_json(view/'runtime_cases.json',cases);atomic_json(r1base/'runtime_cases.json',cases)
    prev={**{k:case[k] for k in ('aid','note_id','hadm_id','subject_id','split')},
        'status':'ok','baseline':['I10'],'validity':['I10'],'refined':['I10','E78.5'],'gold':['I10','E78.5']}
    atomic_json(r1/'evaluation.json',{'complete_inference':True,'resources':{'base_dir':str(r1base)}})
    atomic_json(r1/'canonical_evaluation_inputs_private.json',[{**prev,'refined':['I10']}])
    atomic_json(root/'shared_audit_cost.json',{'tokens_all_original_audit_attempts':{'total_tokens':120}})
    for branch in ('b1','b2'):atomic_json(root/branch/'config.json',{})
    monkeypatch.setattr(ev,'load_study',lambda _:(config,cases,{},{}))
    monkeypatch.setattr(ev,'Retriever',lambda:ref)
    monkeypatch.setattr(ev,'load_evaluation',lambda *a:([prev],{},0))
    monkeypatch.setattr(ev,'branch_records',lambda *a:{case['aid']:{'final_codes':['I10','E78.5']}})
    monkeypatch.setattr(ev,'summarize',lambda *a:dict(failed_or_incomplete=0,accounting_complete=True,
        unfinished_sessions=0,new_api_tokens_all_attempts=dict(prompt_tokens=100,completion_tokens=20,total_tokens=120)))
    assert ev.evaluate(root,r1_evaluation=r1)==0
    report=json.loads((root/'evaluation/evaluation.json').read_text())
    assert report['study_new_tokens']['total_tokens']==240
    rows={r['variant']:r for r in report['results'] if r['unit']=='admission'}
    assert rows['baseline']['f1_micro']==pytest.approx(2/3)
    assert rows['b1']['f1_micro']==1 and rows['b2']['f1_micro']==1
    changed=deepcopy(cases);changed[case['aid']]['notes'][0]['text']='Wrong source'
    atomic_json(r1base/'runtime_cases.json',changed)
    with pytest.raises(Failure) as exc:ev.evaluate(root,r1_evaluation=r1)
    assert exc.value.kind=='comparison_scope'


def test_study_expenditure_counts_new_pilot_calls_but_shared_audits_only_once(tmp_path,monkeypatch):
    from clh_refinement_b_20261126 import costs
    seen=[]
    def shared(ledgers,aids):seen.append(aids);return {'unique_notes':len(aids)}
    monkeypatch.setattr(costs,'shared_cost',shared)
    for label,aids in [('pilot',['one']),('development',['one','two'])]:
        atomic_json(tmp_path/label/'config.json',{'aids':aids,'audit_ledgers':['unused']})
        for b in ('b1','b2'):
            path=tmp_path/label/b
            atomic_json(path/'attempts/x.json',{'inference_sent':True,'stage':'controller','status':'ok',
                'usage':dict(prompt_tokens=100,completion_tokens=20,total_tokens=120)})
            atomic_json(path/'summary.json',{'completed_notes':len(aids),'failed_or_incomplete':0})
    report=costs.rollup(tmp_path,costs.time.time(),0)
    assert report['new_api_tokens_pilot_and_development']['total_tokens']==480
    assert seen==[{'one','two'}] and report['complete']


def test_shared_audit_cost_requires_coverage_of_every_note(tmp_path):
    atomic_json(tmp_path/'config.json',{})
    for i in range(2):
        atomic_json(tmp_path/f'attempts/{i}.json',{'stage':'audit','aid':'one','inference_sent':True,
            'status':'ok','usage':dict(prompt_tokens=100,completion_tokens=20,total_tokens=120)})
    with pytest.raises(Failure) as exc:study.shared_cost([tmp_path],{'one','two'})
    assert exc.value.kind=='audit_accounting'

"""Exercise all 49 reused pilot notes, two recoveries and 306 new notes per arm."""
from argparse import Namespace
import json
from pathlib import Path
from clh_refinement.data import atomic_json,digest
from clh_refinement.run import DEFAULTS
from clh_refinement.protocol import routed_tools
from clh_c_development_20261127_v2 import run as pilot_runtime
from clh_c_full_20261128_v3 import run as runtime
from clh_c_full_20261128_v3 import evaluate as evaluator
from clh_c_full_20261128_v3.tests.test_pipeline import Ref,case,upstream


def test_full_promotion_recovery_and_costs(tmp_path,monkeypatch):
    patients=[str(i) for i in range(1,179)]
    import hashlib
    patients.sort(key=lambda p:hashlib.sha256(('CLH_C_DEV_PILOT_20261127|'+p).encode()).hexdigest())
    cases={};index=0
    for j,patient in enumerate(patients):
        count=(2 if j<19 else 1) if j<30 else (3 if j<40 else 2)
        for n in range(count):
            index+=1;c=case();admission=str(1000+int(patient))
            if 30<=j<35 and n==2:admission=str(2000+int(patient))
            c.update(aid=f'{admission}_{index}',note_id=str(index),hadm_id=admission,subject_id=patient)
            c['notes'][0]['note_id']=str(index);cases[c['aid']]=c
    assert len(cases)==355
    assert len(runtime.select(cases,'pilot'))==49
    source=tmp_path/'source';audit=tmp_path/'audit'
    old={'official_reference':{},'audit_ledgers':[str(audit)]};branch={'settings':{**DEFAULTS}}
    for c in cases.values():
        row=upstream(Ref(False));row['final_codes']=['A'];row['tools']=routed_tools(c,row['audit'],Ref(False),8)
        pilot_runtime.save(source/'b1',branch,c,row)
        for directory,stage in [(audit,'audit'),(source/'b1','controller')]:
            atomic_json(directory/'attempts'/f'{c["aid"]}.json',dict(attempt_id=c['aid']+stage,aid=c['aid'],stage=stage,
                inference_sent=True,status='ok',usage=dict(prompt_tokens=2,completion_tokens=1,total_tokens=3),elapsed_seconds=1))
    for p,d in [(source/'config.json',old),(source/'runtime_cases.json',cases),(source/'b1/config.json',branch)]:atomic_json(p,d)
    (source/'controller_prompt.txt').write_text('Controller')
    monkeypatch.setattr(pilot_runtime,'load_study',lambda p:(old,cases,{},{}))
    monkeypatch.setattr(pilot_runtime,'sources',lambda:{'pilot':'frozen'})
    pilot=tmp_path/'pilot'
    pilot_runtime.prepare(Namespace(source_study=source,output_dir=pilot,cohort='pilot',reuse_pilot=None,
        c24_url='http://127.0.0.1:6546/v1',cov8_url='http://127.0.0.1:6547/v1'))
    selected=pilot_runtime.read(pilot/'runtime_cases.json');failed=list(selected)[:2]
    for arm in runtime.ARMS:
        cfg=pilot_runtime.read(pilot/arm/'config.json')
        for aid,c in selected.items():
            row={'status':'ok','final_codes':['A'],'changes':[]}
            bad=arm=='COV8' and aid in failed
            if bad:row.update(status='fallback_after_failure',error_kind='truncated')
            pilot_runtime.save(pilot/arm,cfg,c,row)
            atomic_json(pilot/arm/'attempts'/f'{aid}.json',dict(attempt_id=arm+aid,aid=aid,stage='controller',
                inference_sent=True,status='truncated' if bad else 'ok',
                usage=dict(prompt_tokens=8 if bad else 2,completion_tokens=2 if bad else 1,total_tokens=10 if bad else 3),elapsed_seconds=1))
    recovery=tmp_path/'recovery';source_cov=pilot_runtime.read(pilot/'COV8/config.json')
    rc={'pilot':str(pilot),'script_sha256':runtime.sha(Path(runtime.__file__).parent/'recovery.py'),
        'source_fingerprints':{},'source_config_hash':digest(source_cov),'selected_aids':failed}
    atomic_json(recovery/'config.json',rc)
    for aid in failed:
        pilot_runtime.save(recovery,rc,selected[aid],{'status':'ok','final_codes':['A'],'changes':[]})
        atomic_json(recovery/'attempts'/f'{aid}.json',dict(attempt_id='recovery'+aid,aid=aid,stage='recovery_addition',inference_sent=True,status='ok',
            usage=dict(prompt_tokens=4,completion_tokens=1,total_tokens=5),elapsed_seconds=1))
    monkeypatch.setattr(runtime,'load_study',lambda p:(old,cases,{},{}))
    monkeypatch.setattr(runtime,'sources',lambda:{'full':'frozen'})
    monkeypatch.setattr(runtime,'Retriever',lambda:Ref(False))
    root=tmp_path/'full'
    runtime.prepare(Namespace(source_study=source,output_dir=root,cohort='full',reuse_pilot=pilot,pilot_recovery=recovery,
        c08_url='http://127.0.0.1:6546/v1',c24_url='http://127.0.0.1:6548/v1',cov8_url='http://127.0.0.1:6547/v1'))
    calls=[]
    class Client:
        def __init__(self,output,settings,config_hash):self.output=output;self.settings=settings
        def plan(self,messages,desired):return {'actual_server_context':65536,'prompt_tokens_preflight':100,'max_tokens':desired}
        def connect(self):pass
        def close(self):pass
        def call(self,aid,stage,messages,schema,validator):
            calls.append((self.output.name,aid,stage))
            atomic_json(self.output/'attempts'/f'{aid}.json',dict(attempt_id=self.output.name+aid,aid=aid,stage=stage,
                inference_sent=True,status='ok',usage=dict(prompt_tokens=4,completion_tokens=1,total_tokens=5),elapsed_seconds=1))
            payload=dict(concepts=[],scan_summary='Full scan') if stage=='discovery' else {'decisions':{'I1':dict(action='keep',old_codes=[],new_codes=[],evidence_refs=[],rule_refs=[],certainty='clear',reason='Keep')}}
            return validator(json.dumps(payload))
    monkeypatch.setattr(runtime,'Client',Client)
    real_summary=runtime.summarize
    def boundary(root,arm,config,cases):
        if any('finished_utc' not in runtime.read(p) for p in (root/arm/'sessions').glob('*.json')):return {}
        return real_summary(root,arm,config,cases)
    monkeypatch.setattr(runtime,'summarize',boundary)
    for arm in runtime.ARMS:assert runtime.run(root,arm)==0
    assert len(calls)==306*3
    assert not any(aid in selected for _,aid,_ in calls)
    assert runtime.read(pilot/'COV8/records'/f'{failed[0]}.json')['status']=='fallback_after_failure'
    assert runtime.read(root/'COV8/records'/f'{failed[0]}.json')['reused_recovery_record_hash']
    gold=tmp_path/'gold';atomic_json(gold/'evaluation.json',dict(split='development',complete_inference=True))
    atomic_json(gold/'canonical_inputs_private.json',[{**{k:c[k] for k in ('aid','note_id','hadm_id','subject_id','split')},
        'gold':['A'],'b1':['A'],'v1':['A']} for c in cases.values()])
    monkeypatch.setattr(evaluator,'Retriever',lambda:type('Reference',(),{'bank':{}})())
    monkeypatch.setattr(evaluator,'canonical_codes',lambda c,b:sorted(set(c)))
    assert evaluator.evaluate(root,gold/'canonical_inputs_private.json',tmp_path/'evaluation',1000)==0
    result=runtime.read(tmp_path/'evaluation/evaluation.json')
    assert result['notes']==355 and result['admissions']==183 and result['patients']==178
    assert result['costs']['COV8']['new_experiment_including_pilot']['recorded_total_tokens']['total_tokens']==306*5+47*3+2*10+2*5

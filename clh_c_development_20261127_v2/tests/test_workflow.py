"""Exercise pilot -> promotion -> full cohort -> evaluation without network."""
from argparse import Namespace
from pathlib import Path
import json

from clh_refinement.data import atomic_json,digest
from clh_refinement.run import DEFAULTS
from clh_refinement.protocol import routed_tools
from clh_c_development_20261127_v2 import run as runtime
from clh_c_development_20261127_v2 import evaluate as evaluator
from clh_c_development_20261127_v2.tests.test_pipeline import Ref,case,upstream


def test_pilot_promotion_and_costs_without_generation_duplicates(tmp_path,monkeypatch):
    source=tmp_path/'source';audit_dir=tmp_path/'audit';cases={};gold=[]
    old={'official_reference':{},'audit_ledgers':[str(audit_dir)]}
    branch={'settings':{**DEFAULTS}}
    for i in range(355):
        a=i%183;c=case();c.update(aid=f'{a}_{i}',note_id=str(i),hadm_id=str(a),subject_id=str(a%178))
        c['notes'][0]['note_id']=str(i);cases[c['aid']]=c
        row=upstream(Ref(False));row.update(aid=c['aid'],config_hash=digest(branch),input_hash=digest(c))
        row['tools']=routed_tools(c,row['audit'],Ref(False),8)
        row.pop('record_hash');row['record_hash']=digest(row)
        atomic_json(source/'b1/records'/f'{c["aid"]}.json',row)
        gold.append({**{k:c[k] for k in ('aid','note_id','hadm_id','subject_id','split')},
            'gold':['A'],'b1':['A','X'],'v1':['A']})
        for directory,stage in [(audit_dir,'audit'),(source/'b1','controller')]:
            atomic_json(directory/'attempts'/f'{c["aid"]}.json',dict(attempt_id=c['aid']+stage,
                aid=c['aid'],stage=stage,inference_sent=True,status='ok',usage=dict(prompt_tokens=2,completion_tokens=1,total_tokens=3),elapsed_seconds=1))
    for p,d in [(source/'config.json',old),(source/'runtime_cases.json',cases),(source/'b1/config.json',branch)]:atomic_json(p,d)
    (source/'controller_prompt.txt').write_text('Controller')
    monkeypatch.setattr(runtime,'load_study',lambda p:(old,cases,{},{}))
    monkeypatch.setattr(runtime,'sources',lambda:{'frozen':'v1'})
    monkeypatch.setattr(runtime,'Retriever',lambda:Ref(False))
    generation=[]
    class Client:
        def __init__(self,output,settings,config_hash):self.output=output;self.settings=settings;self.config_hash=config_hash
        def connect(self):pass
        def close(self):pass
        def call(self,aid,stage,messages,schema,validator):
            assert stage in {'discovery','controller'};generation.append((self.output.name,aid,stage))
            atomic_json(self.output/'attempts'/f'{aid}.json',dict(attempt_id=self.output.name+aid+stage,aid=aid,stage=stage,
                inference_sent=True,status='ok',usage=dict(prompt_tokens=4,completion_tokens=1,total_tokens=5),elapsed_seconds=1))
            content=dict(concepts=[],scan_summary='Read all') if stage=='discovery' else {'decisions':{'I1':{
                'action':'keep','old_codes':[],'new_codes':[],'evidence_refs':[],'rule_refs':[],
                'certainty':'clear','reason':'Keep baseline'}}}
            return validator(json.dumps(content))
    monkeypatch.setattr(runtime,'Client',Client)
    real_summary=runtime.summarize
    def summary_at_boundary(root,arm,config,selected):
        # Avoid quadratic progress-file I/O in a fake zero-latency model run;
        # still exercise the real summary after every completed worker session.
        if any('finished_utc' not in runtime.read(p) for p in (root/arm/'sessions').glob('*.json')):
            return {}
        return real_summary(root,arm,config,selected)
    monkeypatch.setattr(runtime,'summarize',summary_at_boundary)
    pilot=tmp_path/'pilot';full=tmp_path/'full'
    def prepare(root,cohort,reuse=None):
        runtime.prepare(Namespace(source_study=source,output_dir=root,cohort=cohort,reuse_pilot=reuse,
            c24_url='http://127.0.0.1:6546/v1',cov8_url='http://127.0.0.1:6547/v1'))
    prepare(pilot,'pilot')
    pilot_cases=runtime.read(pilot/'runtime_cases.json')
    for arm in runtime.ARMS:assert runtime.run(pilot,arm)==0
    pilot_n=len(generation);assert pilot_n==3*len(pilot_cases)
    assert runtime.run(pilot,'COV8')==0
    assert len(generation)==pilot_n
    prepare(full,'full',pilot)
    for arm in runtime.ARMS:assert runtime.run(full,arm)==0
    assert len(generation)==355*3 and len(set(generation))==355*3
    evaluation=tmp_path/'gold';atomic_json(evaluation/'evaluation.json',dict(split='development',complete_inference=True))
    atomic_json(evaluation/'canonical_inputs_private.json',gold)
    monkeypatch.setattr(evaluator,'Retriever',lambda:type('Ref',(),{'bank':{}})())
    monkeypatch.setattr(evaluator,'canonical_codes',lambda c,b:sorted(set(c)))
    assert evaluator.evaluate(full,evaluation/'canonical_inputs_private.json',tmp_path/'evaluation',1000)==0
    report=runtime.read(tmp_path/'evaluation/evaluation.json')
    assert report['complete_inference'] and report['notes']==355
    assert report['costs']['C24']['new_experiment_including_pilot']['recorded_total_tokens']['total_tokens']==355*5
    assert report['C24_minus_C08_attributable_tokens']['total_tokens']==0
    assert report['bootstrap']['comparisons']['C24_minus_C08']['f1_micro']['difference']==0
    assert report['costs']['COV8']['new_experiment_including_pilot']['recorded_total_tokens']['total_tokens']==355*5
    assert report['costs']['COV8']['attributable_refinement_tokens']['total_tokens']==355*11

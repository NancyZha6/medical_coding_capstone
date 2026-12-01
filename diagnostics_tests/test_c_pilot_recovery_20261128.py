import json
from types import SimpleNamespace
import pytest

import recover_clh_c_pilot_20261128 as recovery
from clh_refinement.data import Failure,atomic_json,digest
from clh_c_development_20261127_v2.tests.test_pipeline import case,concept,Ref,Fake,edit


def test_duplicate_ids_reindexed_without_losing_concepts():
    a=concept();b={**a,'label':'Another condition'}
    result,trace=recovery.normalized_discovery(json.dumps(dict(concepts=[a,b],scan_summary='Full scan')),case())
    assert [c['concept_id'] for c in result['concepts']]==['C1','C2']
    assert trace['exact_duplicates_removed']==0


def test_only_fully_identical_objects_are_removed():
    a=concept();b={**a,'concept_id':'C2'}
    result,trace=recovery.normalized_discovery(json.dumps(dict(concepts=[a,b],scan_summary='Full scan')),case())
    assert len(result['concepts'])==1 and trace['exact_duplicates_removed']==1


def test_same_label_different_state_or_evidence_is_preserved():
    a=concept();b={**a,'concept_id':'C2','claim_state':'affirmed_history_status'}
    c={**a,'concept_id':'C3','reason':'Different source interpretation'}
    result,_=recovery.normalized_discovery(json.dumps(dict(concepts=[a,b,c],scan_summary='Full scan')),case())
    assert len(result['concepts'])==3


def test_normalization_does_not_bypass_source_checks():
    a={**concept(),'evidence_refs':['invented']}
    with pytest.raises(Failure):
        recovery.normalized_discovery(json.dumps(dict(concepts=[a],scan_summary='Full scan')),case())


def test_salvage_uses_latest_complete_eligible_attempt(tmp_path):
    config={'frozen':'yes'};c=case()
    for retry in (0,1):
        payload={'concepts':[concept(),{**concept(),'label':f'Other {retry}'}],'scan_summary':'Full scan'}
        row=dict(aid=c['aid'],retry_index=retry,status='discovery_duplicates',config_hash=digest(config),
            schema_hash=digest(recovery.p.discovery_schema(c)),started_utc=str(retry),
            raw_response={'choices':[{'finish_reason':'stop','message':{'content':json.dumps(payload)}}]})
        atomic_json(tmp_path/'attempts'/f'{c["aid"]}_discovery_{retry}.json',row)
    result,provenance=recovery.salvage(tmp_path,config,c)
    assert result['concepts'][1]['label']=='Other 1'
    assert provenance['source_attempt'].endswith('_1.json')


def test_singleton_recovery_preserves_B1_and_limits_reasons(tmp_path):
    c=case();concepts=[concept(),{**concept(),'concept_id':'C2','label':'Second condition'}]
    discovery={'concepts':concepts,'scan_summary':'Full scan'}
    triage={'coverage':{x['concept_id']:{'disposition':'uncovered','covered_codes':[],'reason':'Missing'} for x in concepts},'priority_ids':['C1','C2']}
    keep={**edit(),'action':'keep','new_codes':[]}
    client=Fake({'recovery_addition_0_0':{'decisions':{'I1':edit('C')}},'recovery_addition_0_1':{'decisions':{'I2':keep}}})
    class Adapter:
        original=SimpleNamespace(output=tmp_path)
        new=client
        def call(self,aid,stage,*args):return discovery if stage=='discovery' else triage
    result=recovery.recover_note(c,{'final_codes':['A']},Adapter(),Ref(),dict(discovery='D',triage='T',addition='A'))
    assert result['final_codes']==['A','C']
    assert len(result['batches'])==2
    assert all(len(b['audit']['issues'])==1 for b in result['batches'])
    assert all(call[2]['$defs']['Decision']['properties']['reason']['maxLength']==400 for call in client.calls)


def test_short_reason_is_enforced_even_without_server_schema():
    answer=edit();answer['reason']='x'*401
    client=Fake({'stage':{'decisions':{'I1':answer}}})
    wrapper=recovery.ShortClient(client)
    with pytest.raises(Failure,match='400'):
        wrapper.call('1_2','stage',lambda f:[{'role':'system','content':'Prompt'}],
            {'$defs':{'Decision':{'properties':{'reason':{}}}}},lambda content:json.loads(content))


def test_fresh_setup_accepts_only_its_lock_file(tmp_path,monkeypatch):
    pilot=tmp_path/'pilot';out=tmp_path/'new';out.mkdir();(out/'.lock').touch()
    config={'cohort':'pilot','identity':{'settings':{}}};cases={};upstream={}
    for i in range(49):
        c=case();c['aid']=f'1_{i}';c['note_id']=str(i);cases[c['aid']]=c
    for name,value in [('runtime_cases.json',cases),('upstream_B1.json',{}),('prompts.json',{})]:
        atomic_json(pilot/name,value)
    for arm in ('C08','C24','COV8'):
        atomic_json(pilot/arm/'config.json',config)
        for i,(aid,c) in enumerate(cases.items()):
            row={'status':'ok','final_codes':['A'],'changes':[]}
            if arm=='COV8' and i<2:row.update(status='fallback_after_failure',error_kind='truncated')
            recovery.save(pilot/arm,config,c,row)
    monkeypatch.setattr(recovery,'load',lambda root,arm:(config,cases,upstream,{}))
    result,*_=recovery.setup(pilot,out)
    assert len(result['selected_aids'])==2
    assert (out/'config.json').exists()


def test_adapter_cache_never_calls_new_client(tmp_path):
    cached=tmp_path/'stages/1_2_discovery.json';atomic_json(cached,{})
    calls=[]
    class Original:
        output=tmp_path
        def call(self,aid,stage,messages,schema,validator):
            calls.append(stage)
            return validator(json.dumps({'concepts':[concept()],'scan_summary':'Whole note'}))
    class New:
        def call(self,*args):raise AssertionError('Unexpected new inference')
    adapter=recovery.Adapter(Original(),New(),{},case(),[])
    result=adapter.call('1_2','discovery',None,None,lambda c:recovery.p.validate_discovery(c,case()))
    assert calls==['discovery'] and len(result['concepts'])==1

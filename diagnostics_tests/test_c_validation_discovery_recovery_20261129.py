"""Evidence-safe discovery normalization and exact full-cohort merge."""
import json
from copy import deepcopy
from types import SimpleNamespace

import pytest
from clh_refinement.data import Failure,digest
from clh_c_full_20261128_v3.tests.test_pipeline import case,concept
from clh_c_full_20261128_v3 import pipeline as p
import recover_clh_c_validation_20261129 as r


def response(concepts):return json.dumps({'concepts':concepts,'scan_summary':'Complete source reviewed'})


def test_deduplication_preserves_every_clinical_field_and_source_order():
    c=concept();c['claim_state']='negated';c['evidence_refs']=['N0P0','N0P0']
    before=deepcopy(c)
    result,log=r.normalize_discovery(response([c]),case())
    assert result['concepts']==[{**before,'evidence_refs':['N0P0']}]
    assert c==before and log[0]['removed_duplicates']==1


def test_same_source_can_support_different_concepts():
    a=concept();b={**concept(),'concept_id':'C2','label':'Different condition'}
    result,log=r.normalize_discovery(response([a,b]),case())
    assert not log and all(c['evidence_refs']==['N0P0'] for c in result['concepts'])


@pytest.mark.parametrize('refs',[['UNKNOWN'],['N0P0','UNKNOWN','N0P0']])
def test_unknown_ids_are_not_dropped_or_mapped(refs):
    with pytest.raises(Failure,match='Unknown source IDs'):
        r.normalize_discovery(response([{**concept(),'evidence_refs':refs}]),case())


def test_duplicate_concepts_are_not_silently_removed():
    with pytest.raises(Failure) as exc:r.normalize_discovery(response([concept(),concept()]),case())
    assert exc.value.kind=='discovery_duplicates'


def write_attempt(folder,cfg,c,refs):
    (folder/'attempts').mkdir(exist_ok=True)
    path=folder/'attempts'/(c['aid']+'_discovery_a.json')
    path.write_text(json.dumps(dict(aid=c['aid'],stage='discovery',status='evidence_error',
        config_hash=digest(cfg),schema_hash=digest(p.discovery_schema(c)),retry_index=1,started_utc='2026-11-29',
        raw_response={'choices':[{'finish_reason':'stop','message':{'content':response([{**concept(),'evidence_refs':refs}])}}]})))
    return path


def test_saved_duplicate_response_reused_without_new_request(tmp_path):
    c=case();cfg={};write_attempt(tmp_path,cfg,c,['N0P0','N0P0'])
    class NoRequests:
        def call(self,*args):raise AssertionError('No inference should be sent')
    adapter=r.Adapter(SimpleNamespace(output=tmp_path),NoRequests(),cfg,{},c,{},[])
    result=adapter.call(c['aid'],'discovery',None,p.discovery_schema(c),lambda text:p.validate_discovery(text,c))
    assert result['concepts'][0]['evidence_refs']==['N0P0']
    assert adapter.provenance[0]['saved_response_repairable']


def test_unknown_saved_id_requires_new_discovery_and_strict_validation(tmp_path):
    c=case();cfg={};write_attempt(tmp_path,cfg,c,['BAD'])
    called=[]
    class New:
        def call(self,aid,stage,messages,schema,validator):
            called.append((stage,messages(''),schema))
            return validator(response([concept()]))
    adapter=r.Adapter(SimpleNamespace(output=tmp_path),New(),cfg,{},c,{},[])
    result=adapter.call(c['aid'],'discovery',lambda f:p.discovery_messages(c,'Prompt',f),p.discovery_schema(c),lambda text:p.validate_discovery(text,c))
    assert result['concepts'][0]['evidence_refs']==['N0P0'] and called[0][0]=='recovery_discovery'
    assert called[0][2]==p.discovery_schema(c)
    assert 'Use only IDs' in called[0][1][0]['content']


def test_source_schema_fingerprint_mismatch_stops_recovery(tmp_path):
    c=case();cfg={};path=write_attempt(tmp_path,cfg,c,['N0P0','N0P0'])
    row=json.loads(path.read_text());row['schema_hash']='tampered';path.write_text(json.dumps(row))
    with pytest.raises(Failure):r.saved_discovery(tmp_path,cfg,c)


def cohort_rows():
    return [dict(aid=str(i),B1=['A'],COV8=['A'],gold=['B'],C08=['A'],C24=['A']) for i in range(121)]


def test_merge_changes_only_selected_note_and_preserves_original_rows():
    original=cohort_rows();before=deepcopy(original)
    result=r.merge_rows(original,'42',{'status':'ok','final_codes':['A','C']},lambda x:x)
    assert original==before and result[42]['COV8']==['A','C']
    assert result[42]['gold']==before[42]['gold']
    assert all(row==before[i] for i,row in enumerate(result) if i!=42)


@pytest.mark.parametrize('record',[dict(status='fallback_after_failure',final_codes=['A']),dict(status='ok',final_codes=['C'])])
def test_failed_or_non_add_only_merge_rejected(record):
    with pytest.raises(Failure):r.merge_rows(cohort_rows(),'42',record,lambda x:x)


def test_original_failed_and_new_successful_requests_both_counted(tmp_path):
    roots=[tmp_path/'old',tmp_path/'recovery']
    for i,root in enumerate(roots):
        (root/'attempts').mkdir(parents=True)
        (root/'attempts'/(str(i)+'.json')).write_text(json.dumps(dict(attempt_id=str(i),aid='42',
            stage='discovery' if i==0 else 'recovery_triage',status='evidence_error' if i==0 else 'ok',
            inference_sent=True,usage={'prompt_tokens':10,'completion_tokens':2,'total_tokens':12},elapsed_seconds=3)))
    usage=r.ev.ledger(roots,{'42'})
    assert usage['recorded_total_tokens']['total_tokens']==24 and usage['sent_attempts']==2
    assert usage['accounting_complete']


def test_recovered_saved_discovery_continues_through_real_add_only_pipeline(tmp_path):
    from clh_c_full_20261128_v3.tests.test_pipeline import Ref,upstream,edit
    c=case();c['split']='validation';source=tmp_path/'source';source.mkdir()
    cfg={};path=write_attempt(source,cfg,c,['N0P0','N0P0']);before=path.read_bytes()
    fresh=tmp_path/'fresh';fresh.mkdir();ref=Ref();u=upstream(ref);calls=[]
    answers={'recovery_triage':dict(coverage={'C1':dict(disposition='uncovered',covered_codes=[],reason='Missing')},priority_ids=['C1']),
             'recovery_addition_0_0':{'decisions':{'I1':edit('C')}}}
    class New:
        output=fresh
        def call(self,aid,stage,messages,schema,validator):
            calls.append(stage)
            return validator(json.dumps(answers[stage]))
    adapter=r.Adapter(SimpleNamespace(output=source),New(),cfg,{},c,u,[])
    result=r.recover_note(c,u,adapter,ref,dict(discovery='D',triage='T',addition='A'))
    assert result['status']=='ok' and set(result['final_codes'])=={'A','C','X'}
    assert calls==['recovery_triage','recovery_addition_0_0'] and path.read_bytes()==before


def test_final_evaluator_keeps_all_notes_and_adds_recovery_costs(tmp_path,monkeypatch):
    output=tmp_path/'recovery';output.mkdir();source=tmp_path/'source';source.mkdir()
    (output/'records').mkdir();(output/'attempts').mkdir();(output/'sessions').mkdir()
    (source/'COV8'/'attempts').mkdir(parents=True)
    cases={str(i):dict(aid=str(i),note_id=str(i),hadm_id=str(i%59),subject_id=str(i%59),split='validation') for i in range(121)}
    rows=[]
    for a,c in cases.items():rows.append({**c,'V1':['A'],'B1':['A'],'C08':['A'],'C24':['A'],'COV8':['A'],'gold':['B']})
    cfg=dict(validation=str(source),selected_aids=['42'],script_sha256=r.sha(r.SCRIPT),source_fingerprints={},dependency_hashes={})
    (output/'config.json').write_text(json.dumps(cfg))
    r.frozen.save(output,cfg,cases['42'],dict(status='ok',final_codes=['A','B'],recovery_provenance=[]))
    (output/'sessions'/'one.json').write_text(json.dumps(dict(finished_utc='done',wall_seconds=4)))
    for i,directory in enumerate([source/'COV8',output]):
        (directory/'attempts'/f'{i}.json').write_text(json.dumps(dict(attempt_id=str(i),aid='42',stage='discovery',
            inference_sent=True,status='evidence_error' if i==0 else 'ok',
            usage=dict(prompt_tokens=10,completion_tokens=2,total_tokens=12),elapsed_seconds=3)))
    original=output/'original_fallback_evaluation';original.mkdir()
    old_report=dict(split='validation',complete_inference=False,status={'COV8':dict(successful_notes=120,failed_notes=1)},
        costs={arm:dict(accounting_complete=True,worker_session_seconds=10) for arm in r.frozen.ARMS},
        B1_reference_refinement_tokens=dict(prompt_tokens=100,completion_tokens=20,total_tokens=120))
    (original/'evaluation.json').write_text(json.dumps(old_report))
    (original/'canonical_inputs_private.json').write_text(json.dumps(rows))
    monkeypatch.setattr(r.validation,'load',lambda *args:({},cases,{},{}))
    monkeypatch.setattr(r.frozen,'Retriever',lambda:SimpleNamespace(bank={}))
    import clh_refinement_v2a_r1.reference as reference
    monkeypatch.setattr(reference,'canonical_codes',lambda codes,bank:list(codes))
    monkeypatch.setattr(r.ev,'paired_bootstrap',lambda rows,repetitions:{'patients':len(rows)})
    destination=output/'evaluation'
    assert r.evaluate(output,destination)==0
    report=json.loads((destination/'evaluation.json').read_text())
    final_rows=json.loads((destination/'canonical_inputs_private.json').read_text())
    assert len(final_rows)==121 and len(r.ev.group(final_rows,['V1','B1',*r.frozen.ARMS]))==59
    assert report['complete_inference'] and report['final_cov8_counts']['successful_notes']==121
    assert report['costs']['COV8']['new_validation_inference']['recorded_total_tokens']['total_tokens']==24
    assert report['costs']['COV8']['attributable_refinement_tokens']['total_tokens']==144
    assert report['costs']['COV8']['worker_session_seconds']==14
    assert sum(a!=b for a,b in zip(rows,final_rows))==1

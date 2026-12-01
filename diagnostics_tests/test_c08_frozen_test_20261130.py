"""Synthetic checks only; never read held-out clinical notes or labels."""
import json
from copy import deepcopy
import pytest
from clh_refinement.data import Failure
import run_clh_c08_test_20261130 as t
from clh_c_full_20261128_v3.tests.test_pipeline import case, Ref, edit


def cohort():
    out={}
    for i in range(84):
        c=case();h=str(100000+i%60);n=str(2000+i)
        c.update(aid=h+'_'+n,hadm_id=h,note_id=n,subject_id=str((i%60)%59),split='test')
        c['notes'][0]['note_id']=n
        out[c['aid']]=c
    return out


def test_exact_test_membership_and_no_gold():
    c=cohort();t.check_cases(c)
    first=next(iter(c))
    c[first]['gold']=['SECRET']
    with pytest.raises(Failure):t.check_cases(c)


@pytest.mark.parametrize('change',['split','count','patient'])
def test_bad_cohort_rejected(change):
    c=cohort();first=next(iter(c))
    if change=='split':c[first]['split']='validation'
    elif change=='count':c.pop(first)
    else:c[first]['subject_id']='new_patient'
    with pytest.raises(Failure):t.check_cases(c)


def audit():
    return dict(coverage={'A':dict(status='supported',evidence_refs=['N0P0'],reason='Explicit')},
        text_review_summary='Whole source reviewed',issues=[dict(issue_id='I1',issue_type='E01',affected_codes=[],
        clinical_concept='Condition',evidence_refs=['N0P0'],reason='Explicit',recommended_action='retrieve_codes',certainty='clear')])


class Reference(Ref):
    bank={'codes':{}}
    def context(self,codes):
        return {'rules':{},'code_checks':[dict(original_code=c,status='valid',description='Existing condition') for c in codes]}


class Fake:
    settings={'initial_output_tokens':4096}
    def __init__(self,failure=None):self.calls=[];self.failure=failure
    def plan(self,messages,desired):return dict(actual_server_context=65536,prompt_tokens_preflight=100,max_tokens=desired)
    def call(self,aid,stage,messages,schema,validator):
        self.calls.append((stage,messages('')))
        if stage=='audit':
            a=audit();a['coverage']['A']['evidence_refs']=['N0P0','N0P0']
            return validator(json.dumps(a))
        if stage=='controller' and self.failure:raise Failure(self.failure,'Stopped')
        answer={'decisions':{'I1':edit('C')}}
        return validator(json.dumps(answer))


def test_fresh_audit_then_compact_controller_no_b1_generation(tmp_path):
    (tmp_path/'audit_normalizations').mkdir();c=case();c['split']='test';client=Fake()
    row=t.refine(c,Reference(),client,dict(auditor='AUDIT',controller='CONTROL'),tmp_path)
    assert row['status']=='ok' and set(row['final_codes'])=={'A','C'}
    assert [s for s,_ in client.calls]==['audit','controller']
    assert row['fresh_audit'] and len(list((tmp_path/'audit_normalizations').glob('*.json')))==1
    payload=client.calls[1][1][1]['content']
    assert payload==json.dumps(json.loads(payload),ensure_ascii=False,separators=(',',':'))
    assert 'gold' not in json.loads(client.calls[0][1][1]['content'])


def test_nonfatal_controller_exhaustion_generates_bounded_b1_fallback(tmp_path):
    (tmp_path/'audit_normalizations').mkdir();client=Fake('attempts_exhausted')
    row=t.refine(case(),Reference(),client,dict(auditor='A',controller='C'),tmp_path)
    assert row['status']=='fallback_after_failure' and row['fallback_to_B1']
    assert [s for s,_ in client.calls]==['audit','controller','fallback_b1_controller']


def test_ambiguous_request_does_not_trigger_b1_fallback(tmp_path):
    (tmp_path/'audit_normalizations').mkdir();client=Fake('transport_error')
    with pytest.raises(Failure):t.refine(case(),Reference(),client,dict(auditor='A',controller='C'),tmp_path)
    assert [s for s,_ in client.calls]==['audit','controller']


def test_patient_bootstrap_point_values_and_repeatability():
    rows=[dict(subject_id='1',gold={'A'},CLH=set(),C08={'A'}),
          dict(subject_id='1',gold={'B'},CLH={'B'},C08={'B'}),
          dict(subject_id='2',gold={'A'},CLH={'A'},C08={'A'})]
    a=t.bootstrap(rows,1000);b=t.bootstrap(rows,1000)
    assert a==b and a['patients']==2
    assert a['C08_minus_CLH']['recall']['difference']==pytest.approx(1/3)
    assert a['C08_minus_CLH']['macro_recall']['difference']==pytest.approx(.25)


def test_synthetic_full_worker_and_evaluation_never_put_gold_in_runtime(tmp_path,monkeypatch):
    from argparse import Namespace
    from clh_refinement.data import digest
    cases=cohort();source=tmp_path/'validation';(source/'C08').mkdir(parents=True)
    recovery=tmp_path/'recovery';recovery.mkdir();(recovery/'config.json').write_text(json.dumps({'validation':str(source)}))
    controller=(t.ROOT/'clh_refinement/prompts/controller.txt').read_text()
    preds=tmp_path/'preds.json';preds.write_text(json.dumps([{'aid':a,'output':c['predicted_codes'],'targets':['A']} for a,c in cases.items()]))
    manifest=tmp_path/'manifest.csv';manifest.write_text('synthetic')
    settings=dict(initial_output_tokens=4096,require_compact=False)
    selected=dict(identity=dict(settings=settings,reference={'fixture':'synthetic'}))
    (source/'C08/config.json').write_text(json.dumps(selected))
    monkeypatch.setattr(t.validation,'load',lambda *args:(selected,{}, {},{'controller':controller}))
    monkeypatch.setattr(t,'INPUTS',dict(predictions=str(preds),notes=str(tmp_path/'unused.parquet'),manifest=str(manifest)))
    monkeypatch.setattr(t,'BASELINE_HASH',digest(t.prediction_projection(preds)))
    monkeypatch.setattr(t,'MANIFEST_HASH',t.sha(manifest))
    monkeypatch.setattr(t,'prepare_cases',lambda settings:(cases,{'selected_notes':84,'selected_admissions':60,'selected_patients':59}))
    monkeypatch.setattr(t,'sources',lambda:{'synthetic':'frozen'})
    class FullRef(Reference):manifest={'fixture':'synthetic'}
    monkeypatch.setattr(t.frozen,'Retriever',FullRef)
    clients=[]
    class FullClient(Fake):
        def __init__(self,*args):super().__init__();clients.append(self)
        def connect(self):pass
        def close(self):pass
    monkeypatch.setattr(t.frozen,'Client',FullClient)
    out=tmp_path/'test'
    t.prepare(Namespace(validation_recovery=recovery,output_dir=out,base_url='http://127.0.0.1:6546/v1'))
    runtime=json.loads((out/'runtime_cases.json').read_text())
    assert all('targets' not in c and 'gold' not in c for c in runtime.values())
    assert t.run(out,True)==0 and not clients[0].calls
    assert t.run(out)==0 and len(clients[1].calls)==168
    assert all('targets' not in json.loads(messages[1]['content']) and 'gold' not in json.loads(messages[1]['content']) for _,messages in clients[1].calls)
    assert t.evaluate(out)==0
    report=json.loads((out/'evaluation/evaluation.json').read_text())
    assert report['complete_inference'] and report['admissions']==60 and report['patients']==59
    assert len(report['results'])==4
    assert t.run(out)==0 and not clients[-1].calls

import json
from copy import deepcopy

import pytest

from clh_refinement.data import Failure,catalogue
from clh_refinement.protocol import routed_tools
from clh_c_full_20261128_v3.pipeline import (c08,c24,cov8,validate_discovery,
    discovery_messages,validate_triage,controller)
from clh_c_full_20261128_v3.run import select
from clh_c_full_20261128_v3.evaluate import ledger,paired_bootstrap
from clh_refinement.data import atomic_json


def case():
    return dict(aid='1_2',note_id='2',hadm_id='1',subject_id='3',split='development',
        notes=[dict(note_id='2',note_type='Discharge summary',text='Diagnosis: a documented condition.')],predicted_codes=['A'])


def concept():
    return dict(concept_id='C1',label='Documented condition',evidence_refs=['N0P0'],
                claim_state='affirmed_current',experiencer='patient',reason='Explicit diagnosis')


class Ref:
    def __init__(self,expanded=True):self.expanded=expanded
    def valid_only(self,codes):return list(codes)
    def checks(self,codes):return [{'original_code':c,'description':'Existing code'} for c in codes]
    def retrieve(self,query,affected,limit):
        return [{'code':'B' if self.expanded and limit==24 else 'C','description':'Condition'}]
    def context(self,codes):return {'rules':{}}
    def rule_provenance(self,rules):return {}


def edit(code='B'):
    return dict(action='add',old_codes=[],new_codes=[code],evidence_refs=['N0P0'],
                rule_refs=[],certainty='clear',reason='Documented')


class Fake:
    def __init__(self,answers):self.answers=answers;self.calls=[];self.settings={'initial_output_tokens':4096}
    def plan(self,messages,desired):return {'actual_server_context':65536,'prompt_tokens_preflight':100,'max_tokens':desired}
    def call(self,aid,stage,make_messages,schema,validator):
        self.calls.append((stage,make_messages(''),schema))
        return validator(json.dumps(self.answers[stage]))


def upstream(reference):
    c=case();issue=dict(issue_id='I1',issue_type='E01',affected_codes=[],
        clinical_concept='Condition',evidence_refs=['N0P0'],reason='Source',recommended_action='retrieve_codes',certainty='clear')
    audit={'coverage':{},'issues':[issue],'text_review_summary':'Full scan'}
    return dict(record_hash='frozen',audit=audit,tools=routed_tools(c,audit,reference,8),
        final_codes=['A','X'],changes=[],status='ok')


def test_discovery_has_no_baseline_or_gold_input():
    c=case();c['predicted_codes']=['SECRET_CODE'];c['targets']=['SECRET_GOLD']
    payload=json.dumps(discovery_messages(c,'Prompt'))
    assert 'SECRET_CODE' not in payload and 'SECRET_GOLD' not in payload


def test_discovery_rejects_invented_or_duplicate_evidence():
    c=concept();c['evidence_refs']=['bad']
    with pytest.raises(Failure):validate_discovery(json.dumps({'concepts':[c],'scan_summary':'Read'}),case())
    c=concept()
    with pytest.raises(Failure):validate_discovery(json.dumps({'concepts':[c,c],'scan_summary':'Read'}),case())


def test_negated_concept_cannot_be_routed():
    c=concept();c['claim_state']='negated'
    response={'coverage':{'C1':dict(disposition='uncovered',covered_codes=[],reason='Source')},'priority_ids':['C1']}
    with pytest.raises(Failure):validate_triage(json.dumps(response),[c],['A'])


def test_c24_starts_from_baseline_and_not_B1_final():
    ref=Ref();u=upstream(ref);client=Fake({'controller':{'decisions':{'I1':edit()}}})
    result=c24(case(),u,ref,client,'Controller')
    assert result['final_codes']==['A','B']
    assert 'X' not in result['final_codes']
    assert json.loads(client.calls[0][1][1]['content'])['predicted_codes']==['A']


def test_identical_c24_tools_do_not_reuse_noncompact_decision():
    ref=Ref(False);client=Fake({'controller':{'decisions':{'I1':edit('C')}}});u=upstream(ref)
    result=c24(case(),u,ref,client,'Controller')
    assert not result['decision_reused'] and len(client.calls)==1
    assert result['final_codes']==['A','C']


def test_top8_control_uses_identical_compact_encoding():
    ref=Ref(False);u=upstream(ref)
    clients=[Fake({'controller':{'decisions':{'I1':edit('C')}}}) for _ in range(2)]
    c08(case(),u,ref,clients[0],'Controller');c24(case(),u,ref,clients[1],'Controller')
    assert clients[0].calls[0][1]==clients[1].calls[0][1]
    content=clients[0].calls[0][1][1]['content']
    assert content==json.dumps(json.loads(content),ensure_ascii=False,separators=(',',':'))


def test_cov8_addition_preserves_every_B1_code():
    ref=Ref();u=upstream(ref)
    client=Fake({'discovery':dict(concepts=[concept()],scan_summary='Whole note'),
        'triage':dict(coverage={'C1':dict(disposition='uncovered',covered_codes=[],reason='Missing')},priority_ids=['C1']),
        'addition_0':{'decisions':{'I1':edit('C')}}})
    result=cov8(case(),u,ref,client,dict(discovery='D',triage='T',addition='A'))
    assert result['final_codes']==['A','C','X']
    assert [c[0] for c in client.calls]==['discovery','triage','addition_0']
    assert 'predicted_codes' not in json.loads(client.calls[0][1][1]['content'])


def test_add_only_rejects_delete_even_if_api_ignores_schema():
    ref=Ref();u=upstream(ref);bad={**edit(),'action':'delete','old_codes':['A'],'new_codes':[]}
    client=Fake({'addition_0':{'decisions':{'I1':bad}}})
    with pytest.raises(Failure,match='delete or replace'):
        controller(case(),u['audit'],u['tools'],ref,client,'Prompt','addition_0',True)


def test_empty_discovery_skips_triage_and_controller():
    client=Fake({'discovery':dict(concepts=[],scan_summary='Read')});ref=Ref();u=upstream(ref)
    result=cov8(case(),u,ref,client,dict(discovery='D'))
    assert result['final_codes']==u['final_codes'] and len(client.calls)==1


def test_cov8_payloads_and_behavior_match_v1():
    from clh_c_development_20261127.pipeline import cov8 as old_cov8
    ref=Ref();u=upstream(ref);answers={
        'discovery':dict(concepts=[concept()],scan_summary='Whole note'),
        'triage':dict(coverage={'C1':dict(disposition='uncovered',covered_codes=[],reason='Missing')},priority_ids=['C1']),
        'addition_0':{'decisions':{'I1':edit('C')}}}
    old_client,new_client=Fake(answers),Fake(answers)
    prompts=dict(discovery='D',triage='T',addition='A')
    old=old_cov8(case(),u,ref,old_client,prompts)
    new=cov8(case(),u,ref,new_client,prompts)
    assert old==new
    assert [c[:2] for c in old_client.calls]==[c[:2] for c in new_client.calls]


def test_unknown_usage_not_zero_and_shared_stage_filter(tmp_path):
    atomic_json(tmp_path/'attempts/a.json',dict(attempt_id='a',aid='1',stage='controller',inference_sent=True,status='in_flight',usage=None))
    assert not ledger([tmp_path],{'1'})['accounting_complete']
    assert ledger([tmp_path],{'1'},{'audit'})['accounting_complete']


def test_bootstrap_identical_outputs_zero_intervals():
    rows=[dict(subject_id=str(i),gold=['A'],B1=['A'],C08=['A'],C24=['A'],COV8=['A']) for i in range(3)]
    result=paired_bootstrap(rows,1000)
    for comparison in result['comparisons'].values():
        for metric in comparison.values():assert metric['ci95_low']==metric['ci95_high']==metric['difference']==0


def test_patient_selection_preserves_all_notes_and_rejects_other_split():
    cases={}
    for i in range(355):
        admission=i%183;c=case();c.update(aid=f'{admission}_{i}',note_id=str(i),hadm_id=str(admission),subject_id=str(admission%178))
        cases[c['aid']]=c
    selected=select(cases,'pilot');patients={c['subject_id'] for c in selected.values()}
    assert len(patients)==30
    assert set(selected)=={a for a,c in cases.items() if c['subject_id'] in patients}
    next(iter(cases.values()))['split']='test'
    with pytest.raises(Failure):select(cases,'pilot')

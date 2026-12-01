import json
import pytest
from clh_refinement.data import Failure
from recover_clh_c_full_20261128 import normalize_triage,GuardedClient
from clh_c_full_20261128_v3.tests.test_pipeline import concept


def normalize(coverage,priorities,concepts=None,codes=None):
    return normalize_triage(json.dumps(dict(coverage=coverage,priority_ids=priorities)),concepts or [concept()],codes or ['A'])


def test_valid_triage_is_unchanged():
    coverage={'C1':dict(disposition='uncovered',covered_codes=[],reason='Missing')}
    result,changes=normalize(coverage,['C1'])
    assert result==dict(coverage=coverage,priority_ids=['C1']) and changes==[]


@pytest.mark.parametrize('entry',[dict(disposition='covered',covered_codes=[],reason='Conflict'),dict(disposition='uncovered',covered_codes=['A'],reason='Conflict'),dict(disposition='covered',covered_codes=['BAD'],reason='Conflict')])
def test_conflicts_are_deferred_not_upgraded(entry):
    result,changes=normalize({'C1':entry},['C1'])
    assert result['coverage']['C1']['disposition']=='defer'
    assert result['coverage']['C1']['covered_codes']==[] and result['priority_ids']==[]
    assert changes


def test_negated_priority_removed_without_promoting_another_concept():
    a={**concept(),'claim_state':'negated'};b={**concept(),'concept_id':'C2','label':'Other'}
    coverage={cid:dict(disposition='uncovered',covered_codes=[],reason='Missing') for cid in ('C1','C2')}
    result,_=normalize(coverage,['C1'],[a,b])
    assert result['priority_ids']==[] and result['coverage']['C2']['disposition']=='uncovered'
    assert a['claim_state']=='negated'


def test_missing_coverage_is_not_fabricated():
    with pytest.raises(Failure):normalize({},[])


def test_covered_priority_is_removed_but_coverage_retained():
    result,_=normalize({'C1':dict(disposition='covered',covered_codes=['A'],reason='Existing')},['C1'])
    assert result['coverage']['C1']['disposition']=='covered' and result['priority_ids']==[]


def test_singleton_schema_restricts_source_ids_and_checks_locally():
    captured=[]
    class Client:
        def call(self,aid,stage,messages,schema,validator):
            captured.append(schema)
            return validator(json.dumps({'decisions':{'I1':{'evidence_refs':['unrelated']}}}))
    schema={'$defs':{'Decision':{'properties':{'evidence_refs':{'items':{}}}}}}
    messages=lambda f:[{'role':'system','content':'Prompt'},{'role':'user','content':json.dumps({'audit':{'issues':[{'evidence_refs':['N0P0']}]}})}]
    with pytest.raises(Failure):GuardedClient(Client()).call('1_2','recovery_addition_1_0',messages,schema,lambda c:c)
    assert captured[0]['$defs']['Decision']['properties']['evidence_refs']['items']['enum']==['N0P0']

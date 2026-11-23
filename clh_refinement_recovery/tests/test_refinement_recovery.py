"""Synthetic refinement recovery, provenance, accounting, and formatting tests."""
from copy import deepcopy
import json
from pathlib import Path
import sys

import httpx
import pytest

from clh_refinement.client import usage_summary
from clh_refinement.data import Failure, atomic_json, digest
from clh_refinement.evaluate import load_evaluation, admission_union, metrics
from clh_refinement.protocol import audit_schema, validate_audit
from clh_refinement.reference import OfficialRetriever
from clh_refinement.run import DEFAULTS, ROOT as BASE_ROOT, make_config
from clh_refinement_recovery.core import (build_view, canonical_code, deduplicate_audit,
                                          load_base, offline_audit, sha)
from clh_refinement_recovery.run import RecoveryClient


@pytest.fixture(scope='module')
def reference():
    return OfficialRetriever()


def case(aid='10_100'):
    a,n=aid.split('_')
    return {'aid':aid,'note_id':n,'hadm_id':a,'subject_id':a,'split':'development',
            'predicted_codes':['I10'],
            'notes':[{'note_id':n,'note_type':'test','text':'Documented hypertension and hyperlipidemia.'}]}


def audit(duplicate=False,missing=False):
    refs=['N0P0','N0P0'] if duplicate else ['N0P0']
    return {'coverage':{'I10':{'status':'supported','evidence_refs':refs,'reason':'Explicit diagnosis.'}},
            'text_review_summary':'Complete note reviewed.',
            'issues':[{'issue_id':'I1','issue_type':'E01','affected_codes':[],
                       'clinical_concept':'Hyperlipidemia, unspecified','evidence_refs':refs,
                       'reason':'Explicit diagnosis.','recommended_action':'retrieve_codes','certainty':'clear'}] if missing else []}


def raw(content,finish='stop'):
    return {'choices':[{'finish_reason':finish,'message':{'content':json.dumps(content)}}],
            'usage':{'prompt_tokens':100,'completion_tokens':20,'total_tokens':120}}


def make_base(tmp_path,reference):
    base=tmp_path/'base';base.mkdir();(base/'.lock').touch()
    for n in ('records','attempts','sessions'):(base/n).mkdir()
    cases={a:case(a) for a in ('10_100','20_200','30_300')}
    pred=tmp_path/'baseline.json'
    atomic_json(pred,[{'aid':a,'output':['I10'],'targets':['I10','E78.5'] if a!='30_300' else ['I10','S12.112A']} for a in cases])
    manifest=tmp_path/'manifest.csv'
    manifest.write_text('aid,note_id,hadm_id,subject_id,split\n'+''.join(
        f"{a},{c['note_id']},{c['hadm_id']},{c['subject_id']},development\n" for a,c in cases.items()))
    settings={**DEFAULTS,'predictions':str(pred),'manifest':str(manifest),'notes':str(tmp_path/'unused.jsonl'),
              'expected_baseline_notes':3,'all_notes':True}
    cohort={'selected_notes':3,'selected_admissions':3,'selected_patients':3,'split':'development'}
    prompts={n:(BASE_ROOT/'prompts'/f'{n}.txt').read_text() for n in ('auditor','controller')}
    config=make_config(settings,cases,cohort,reference,prompts)
    atomic_json(base/'config.json',config);atomic_json(base/'runtime_cases.json',cases)
    for a,c in cases.items():
        r={'aid':a,'status':'ok' if a=='30_300' else 'fallback_after_failure',
           'error_kind':None if a=='30_300' else 'truncated' if a=='10_100' else 'attempts_exhausted',
           'baseline_codes':['I10'],'validity_codes':['I10'],
           'final_codes':['I10','S12112A'] if a=='30_300' else ['I10'],
           'changes':[],'audit':None,'tools':{},'config_hash':digest(config),'input_hash':digest(c)}
        r['record_hash']=digest(r);atomic_json(base/'records'/f'{a}.json',r)
        if a=='30_300':continue
        attempt={'attempt_id':a+'_audit_old','aid':a,'stage':'audit','config_hash':digest(config),
                 'schema_hash':digest(audit_schema(c)),'status':'truncated' if a=='10_100' else 'evidence_error',
                 'inference_sent':True,'started_utc':'2026-11-16T00:00:00Z',
                 'raw_response':raw(audit(duplicate=a=='20_200',missing=True),'length' if a=='10_100' else 'stop')}
        attempt['usage']=attempt['raw_response']['usage']
        atomic_json(base/'attempts'/f"{attempt['attempt_id']}.json",attempt)
    atomic_json(base/'summary.json',{'cohort':cohort,'inference_session_seconds_sum':10})
    return base,cases


def test_dedup_is_only_change_and_original_validator_passes():
    original=audit(duplicate=True,missing=True);before=deepcopy(original)
    with pytest.raises(Failure):validate_audit(json.dumps(original),case())
    fixed,patches=deduplicate_audit(json.dumps(original),case())
    assert len(patches)==2 and original==before
    assert fixed['coverage']['I10']['evidence_refs']==['N0P0']
    assert fixed['issues'][0]['reason']==original['issues'][0]['reason']
    assert fixed['issues'][0]['evidence_refs']==['N0P0']


def test_unknown_id_is_not_removed():
    a=audit(True);a['coverage']['I10']['evidence_refs']+=['FAKE_SOURCE']
    with pytest.raises(Failure,match='Evidence'):
        deduplicate_audit(json.dumps(a),case())


def test_truncated_json_cannot_be_repaired():
    with pytest.raises(Failure,match='complete JSON'):
        deduplicate_audit('{"coverage":',case())


@pytest.mark.parametrize('code,expected',[('S12112A','S12.112A'),('W19XXXA','W19.XXXA'),
    ('I10','I10'),('E785','E78.5'),('FAKE_CODE','FAKE_CODE'),('S12.112A','S12.112A')])
def test_formatting_preserves_identity(reference,code,expected):
    assert canonical_code(code,reference.bank)==expected


def test_frozen_base_and_offline_repair_no_source_mutation(tmp_path,reference):
    base,cases=make_base(tmp_path,reference)
    config,_,records,_,_,failed=load_base(base,reference)
    assert failed==['10_100','20_200']
    before={p:sha(p) for p in base.rglob('*.json')}
    repair=offline_audit(base,'20_200',cases['20_200'])
    assert len(repair['patches'])==2 and repair['new_api_tokens']==0
    assert offline_audit(base,'10_100',cases['10_100']) is None
    assert before=={p:sha(p) for p in base.rglob('*.json')}


def test_canonical_view_same_policy_for_gold_and_all_variants(tmp_path,reference):
    base,cases=make_base(tmp_path,reference)
    config,_,original,_,_,_=load_base(base,reference)
    source_hashes={p:sha(p) for p in (base/'records').glob('*.json')}
    view=build_view(tmp_path/'view',config,cases,original,{}, {'recorded_api_tokens_all_attempts':{'total_tokens':240}},reference)
    canonical=json.loads((view/'evaluation_inputs/canonical_baseline_predictions.json').read_text())
    rows,statuses,partial=load_evaluation(view,view/'evaluation_inputs/canonical_baseline_predictions.json',Path(config['settings']['manifest']))
    assert rows[-1]['refined']==['I10','S12.112A']
    assert metrics(admission_union(rows),'refined')['TP']==4
    assert statuses=={'fallback_after_failure':2,'ok':1} and partial==0
    assert len(json.loads((view/'formatting_changes.json').read_text()))==1
    assert source_hashes=={p:sha(p) for p in (base/'records').glob('*.json')}
    assert json.loads((base/'records/30_300.json').read_text())['final_codes']==['I10','S12112A']
    view_hashes={p:sha(p) for p in view.rglob('*.json')}
    assert build_view(tmp_path/'view',config,cases,original,{}, {'recorded_api_tokens_all_attempts':{'total_tokens':240}},reference)==view
    assert view_hashes=={p:sha(p) for p in view.rglob('*.json')}


def test_recovery_only_three_new_calls_and_no_double_counting(tmp_path,reference,monkeypatch):
    import clh_refinement_recovery.run as runner
    base,cases=make_base(tmp_path,reference)
    calls=[]
    def handler(request):
        if request.url.path=='/v1/models':
            return httpx.Response(200,json={'data':[{'id':'qwen38-27b','root':DEFAULTS['expected_model_root'],'max_model_len':65536}]})
        if request.url.path=='/tokenize':return httpx.Response(200,json={'count':1000})
        p=json.loads(request.content);calls.append(p)
        if 'coverage' in p['structured_outputs']['json']['properties']:
            return httpx.Response(200,json=raw(audit(missing=True)))
        correction={'decisions':{'I1':{'action':'add','old_codes':[],'new_codes':['E78.5'],
                    'evidence_refs':['N0P0'],'rule_refs':[],'certainty':'clear','reason':'Explicit diagnosis.'}}}
        return httpx.Response(200,json=raw(correction))
    cls=runner.RecoveryClient
    def factory(*a,**kw):
        return cls(*a,**kw,client=httpx.Client(transport=httpx.MockTransport(handler)))
    monkeypatch.setattr(runner,'RecoveryClient',factory)
    output=tmp_path/'recovery'
    monkeypatch.setattr(sys,'argv',['recovery','--base-dir',str(base),'--output-dir',str(output),'--dry-run'])
    assert runner.main()==0 and calls==[]
    monkeypatch.setattr(sys,'argv',['recovery','--output-dir',str(output),'--preflight-only'])
    assert runner.main()==0 and calls==[]
    plans=json.loads((output/'preflight_plan.json').read_text())
    assert [(p['stage'],p['max_tokens']) for p in plans]==[('audit',30000),('controller',4096)]
    monkeypatch.setattr(sys,'argv',['recovery','--output-dir',str(output)])
    assert runner.main()==0
    assert len(calls)==3 and [c['max_tokens'] for c in calls]==[30000,4096,4096]
    s=json.loads((output/'summary.json').read_text())
    assert s['completed_recovery_notes']==2 and s['combined_completed_notes']==3
    assert s['base_api_tokens_all_attempts']['total_tokens']==240
    assert s['recovery_api_tokens_all_attempts']['total_tokens']==360
    assert s['recorded_api_tokens_all_attempts']['total_tokens']==600
    assert runner.main()==0 and len(calls)==3  # Saved stages/results are reused, not re-billed.
    monkeypatch.setattr(sys,'argv',['recovery','--output-dir',str(output),'--report-only'])
    assert runner.main()==0
    view=output/'combined_canonical'
    rows,statuses,_=load_evaluation(view,view/'evaluation_inputs/canonical_baseline_predictions.json',Path(json.loads((base/'config.json').read_text())['settings']['manifest']))
    assert statuses=={'ok':3} and metrics(admission_union(rows),'refined')['FN']==0


def test_mutated_base_record_is_rejected(tmp_path,reference):
    base,_=make_base(tmp_path,reference)
    path=base/'records/30_300.json';row=json.loads(path.read_text());row['final_codes']=[];atomic_json(path,row)
    with pytest.raises(Failure,match='checksum'):
        load_base(base,reference)

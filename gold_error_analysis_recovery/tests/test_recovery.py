"""Synthetic base run and mock API; never access the lab server or patient notes."""
import copy
import json
from pathlib import Path
import sys

import httpx
import pytest

from gold_error_analysis import protocol
from gold_error_analysis.data import Failure
from gold_error_analysis.tests.test_gold_analysis import source, setup_case, answer, server, invoke
from gold_error_analysis_recovery import core, run as recovery


def fixed_answer():
    value = answer()
    group = {k:v for k,v in value['issues'][0].items() if k not in {'difference_ids','is_replacement'}}
    group['group_id'] = 'G0001'
    return {'admission_id':'101','assignments':{'FP0001':'G0001','FN0001':'G0001'},
            'groups':[group],'overall_reason':value['overall_reason']}


def api(value):
    return httpx.Response(200,json={'choices':[{'finish_reason':'stop','message':{'content':json.dumps(value)}}],
        'usage':{'prompt_tokens':150,'completion_tokens':200,'total_tokens':350}})


def broken_flag_answer():
    value = answer()
    fp = value['issues'][0]
    fp.update(difference_ids=['FP0001'],error_type='E02_UNSUPPORTED_CODE')
    fn = copy.deepcopy(fp)
    fn.update(difference_ids=['FN0001'],error_type='E01_MISSING_DIAGNOSIS',is_replacement=False)
    value['issues'].append(fn)
    return value


def recovery_command(source, monkeypatch, *extra):
    root = source[0]
    monkeypatch.setattr(sys,'argv',['recovery','--base-run',str(root/'out'),'--output-dir',str(root/'recovery'),*extra])
    return recovery.main()


def fingerprints(path):
    return {str(p.relative_to(path)):p.read_bytes() for p in path.rglob('*') if p.is_file()}


def test_unary_flag_repair_changes_only_the_audited_boolean(source, monkeypatch):
    case,_,_,_ = setup_case(monkeypatch,source)
    value = broken_flag_answer()
    original = copy.deepcopy(value)
    fixed, repairs = core.repair_flags(value,case)
    assert value==original
    expected = copy.deepcopy(original)
    expected['issues'][0]['is_replacement'] = False
    assert fixed==expected
    assert repairs[0]['path']=='issues[0].is_replacement'
    assert repairs[0]['before'] is True and repairs[0]['after'] is False
    assert protocol.validate_content(json.dumps(fixed),case)[0]['classification_status']=='classified'


def test_flag_repair_cannot_hide_missing_or_duplicate_differences(source, monkeypatch):
    case,_,_,_ = setup_case(monkeypatch,source)
    for mode in ['missing','duplicate','unknown']:
        value = broken_flag_answer()
        if mode=='missing': value['issues'].pop()
        elif mode=='duplicate': value['issues'].append(copy.deepcopy(value['issues'][1]))
        else: value['issues'][1]['difference_ids']=['FN9999']
        attempt = {'raw_response':{'choices':[{'finish_reason':'stop','message':{'content':json.dumps(value)}}]}}
        with pytest.raises(Failure):
            core.offline_candidate(attempt,case)


def test_fixed_map_requires_all_ids_and_preserves_replacement_grouping(source, monkeypatch):
    case,_,_,_ = setup_case(monkeypatch,source)
    schema = core.fixed_schema(case)
    assert schema['properties']['assignments']['required']==['FP0001','FN0001']
    assert schema['properties']['assignments']['additionalProperties'] is False
    value = fixed_answer()
    analysis,wire,_ = core.convert_fixed(json.dumps(value),case)
    assert len(analysis['issues'])==1
    assert wire['issues'][0]['is_replacement'] is True
    assert wire['issues'][0]['difference_ids']==['FP0001','FN0001']


@pytest.mark.parametrize('change',['missing','unknown','unknown_group','duplicate_group','unused_group',
                                   'wrong_taxonomy','bad_evidence','extra_flag','duplicate_json_key'])
def test_fixed_map_rejects_errors_instead_of_filling_defaults(source, monkeypatch, change):
    case,_,_,_ = setup_case(monkeypatch,source)
    value = fixed_answer()
    if change=='missing': value['assignments'].pop('FN0001')
    elif change=='unknown': value['assignments']['FN9999']='G0001'
    elif change=='unknown_group': value['assignments']['FN0001']='G9999'
    elif change=='duplicate_group': value['groups'].append(copy.deepcopy(value['groups'][0]))
    elif change=='unused_group':
        value['groups'].append(dict(value['groups'][0],group_id='G0002'))
    elif change=='wrong_taxonomy': value['groups'][0]['error_type']='E01_MISSING_DIAGNOSIS'
    elif change=='bad_evidence': value['groups'][0]['evidence_refs']=['N99P99']
    elif change=='extra_flag': value['groups'][0]['is_replacement']=True
    content = json.dumps(value)
    if change=='duplicate_json_key': content=content.replace('"FP0001": "G0001"','"FP0001": "G0001", "FP0001": "G0001"')
    with pytest.raises(Failure):
        core.convert_fixed(content,case)


def test_single_sided_groups_cannot_acquire_a_true_replacement_flag(source, monkeypatch):
    case,_,_,_ = setup_case(monkeypatch,source)
    value = fixed_answer()
    value['assignments']['FN0001']='G0002'
    value['groups'][0]['error_type']='E02_UNSUPPORTED_CODE'
    value['groups'].append(dict(value['groups'][0],group_id='G0002',error_type='E01_MISSING_DIAGNOSIS'))
    _,wire,_ = core.convert_fixed(json.dumps(value),case)
    assert all(i['is_replacement'] is False for i in wire['issues'])


def test_offline_recovery_preserves_base_bytes_and_does_not_double_count_usage(source, monkeypatch):
    calls = server(monkeypatch,lambda p,n:api(broken_flag_answer()))
    assert invoke(monkeypatch,source)==1 and len(calls)==3
    before = fingerprints(source[0]/'out')
    monkeypatch.setattr(recovery.httpx,'Client',lambda **kw:pytest.fail('Offline repair must not contact any server'))
    assert recovery_command(source,monkeypatch,'--offline-only')==0
    summary = json.loads((source[0]/'recovery/combined_summary.json').read_text())
    assert summary['completed_admissions']==2 and summary['recovered_admissions']==1
    assert summary['tokens_all_recorded_attempts']['total_tokens']==1050
    assert summary['recovery_tokens_all_attempts']['total_tokens']==0
    assert summary['recovery_source_counts']=={'offline_structural_repair':1}
    assert fingerprints(source[0]/'out')==before
    assert recovery_command(source,monkeypatch,'--report-only')==0
    record = json.loads((source[0]/'recovery/records/101.json').read_text())
    record['analysis']['issues'][0]['reason']='Changed after validation'
    (source[0]/'recovery/records/101.json').write_text(json.dumps(record))
    assert recovery_command(source,monkeypatch,'--report-only')==1


def test_online_recovery_calls_only_missing_case_and_full_validator_replays(source, monkeypatch):
    def behavior(payload,n):
        if 'assignments' in payload['structured_outputs']['json']['properties']:
            return api(fixed_answer())
        value=answer()
        value['issues'][0].update(difference_ids=['FP0001'],is_replacement=False)
        return api(value)
    calls=server(monkeypatch,behavior)
    assert invoke(monkeypatch,source)==1
    before=fingerprints(source[0]/'out')
    assert recovery_command(source,monkeypatch)==0
    assert len(calls)==4
    summary=json.loads((source[0]/'recovery/combined_summary.json').read_text())
    assert summary['completed_admissions']==2
    assert summary['tokens_all_recorded_attempts']['total_tokens']==1400
    assert summary['recovery_source_counts']=={'fixed_assignment_recovery':1}
    assert fingerprints(source[0]/'out')==before
    assert recovery_command(source,monkeypatch)==0 and len(calls)==4


def test_failed_recovery_costs_are_kept_and_retry_is_explicit(source, monkeypatch):
    state={'valid':False}
    def behavior(payload,n):
        if 'assignments' in payload['structured_outputs']['json']['properties']:
            value=fixed_answer()
            if not state['valid']: value['assignments'].pop('FN0001')
            return api(value)
        value=answer();value['issues'][0].update(difference_ids=['FP0001'],is_replacement=False)
        return api(value)
    calls=server(monkeypatch,behavior)
    assert invoke(monkeypatch,source)==1
    assert recovery_command(source,monkeypatch)==1 and len(calls)==6
    assert recovery_command(source,monkeypatch)==1 and len(calls)==6
    state['valid']=True
    assert recovery_command(source,monkeypatch,'--retry-failed')==0 and len(calls)==7
    summary=json.loads((source[0]/'recovery/combined_summary.json').read_text())
    assert summary['tokens_all_recorded_attempts']['total_tokens']==2450


def test_changed_base_inputs_are_not_silently_accepted(source, monkeypatch):
    server(monkeypatch,lambda p,n:api(broken_flag_answer()))
    assert invoke(monkeypatch,source)==1
    path=source[0]/'predictions.json'
    rows=json.loads(path.read_text());rows[0]['targets']=['I11.0'];path.write_text(json.dumps(rows))
    with pytest.raises(Failure,match='Base code, inputs, prompts or settings changed'):
        recovery_command(source,monkeypatch,'--offline-only')

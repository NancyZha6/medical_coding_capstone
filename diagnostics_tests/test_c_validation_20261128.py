"""Validation isolation and bounded, non-gold recovery routing."""
from types import SimpleNamespace
from copy import deepcopy
import json
import pytest
import run_clh_c_validation_20261128 as v
from clh_refinement.data import Failure


def cohort():
    result = {}
    for i in range(121):
        aid = str(i)
        result[aid] = dict(aid=aid, note_id=str(i), hadm_id=str(i % 59),
                          subject_id=str(i % 59), split='validation', notes=[], predicted_codes=[])
    return result


def test_accepts_exact_validation_runtime_cohort():
    v.check_cases(cohort())


@pytest.mark.parametrize('change', ['test', 'development', 'gold', 'missing', 'wrong_patient'])
def test_rejects_leakage_or_incomplete_cohort(change):
    cases = cohort()
    if change in ('test', 'development'): cases['0']['split'] = change
    elif change == 'gold': cases['0']['gold'] = ['A']
    elif change == 'missing': cases.pop('0')
    else: cases['0']['subject_id'] = 'new_patient'
    with pytest.raises(Failure): v.check_cases(cases)


@pytest.mark.parametrize('stage,status', [('triage','claim_state'), ('triage','coverage_error'), ('addition_1','evidence_error')])
def test_only_known_structural_failures_route_to_conservative_recovery(tmp_path, monkeypatch, stage, status):
    (tmp_path/'attempts').mkdir()
    (tmp_path/'attempts'/'A_1.json').write_text(json.dumps(dict(stage=stage,status=status)))
    def fail(*args): raise Failure('attempts_exhausted','Exhausted')
    monkeypatch.setattr(v,'original_execute',fail)
    captured=[]
    monkeypatch.setattr(v,'Adapter',lambda *args:captured.append(args) or 'adapter')
    monkeypatch.setattr(v,'recover_note',lambda *args:dict(status='ok',final_codes=['A']))
    result=v.execute('COV8',dict(aid='A'),{},None,SimpleNamespace(output=tmp_path),{}, {})
    assert result['conservative_recovery_used'] and captured


@pytest.mark.parametrize('kind,arm', [('transport_error','COV8'),('attempts_exhausted','C08'),('attempts_exhausted','C24')])
def test_never_retries_ambiguous_or_other_arm_errors(tmp_path,monkeypatch,kind,arm):
    def fail(*args): raise Failure(kind,'Stopped')
    monkeypatch.setattr(v,'original_execute',fail)
    with pytest.raises(Failure) as exc: v.execute(arm,dict(aid='A'),{},None,SimpleNamespace(output=tmp_path),{}, {})
    assert exc.value.kind==kind


def test_unrelated_schema_error_is_not_silently_normalized(tmp_path,monkeypatch):
    (tmp_path/'attempts').mkdir()
    (tmp_path/'attempts'/'A_1.json').write_text(json.dumps(dict(stage='triage',status='response_schema')))
    def fail(*args): raise Failure('attempts_exhausted','Exhausted')
    monkeypatch.setattr(v,'original_execute',fail)
    with pytest.raises(Failure):v.execute('COV8',dict(aid='A'),{},None,SimpleNamespace(output=tmp_path),{}, {})

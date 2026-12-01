from types import SimpleNamespace
import pytest
from clh_refinement.data import Failure,atomic_json
from clh_c_full_20261128_v3 import execution


def test_duplicate_discovery_routes_to_pinned_recovery(tmp_path,monkeypatch):
    atomic_json(tmp_path/'attempts/1_2_discovery_a.json',dict(stage='discovery',status='discovery_duplicates'))
    def fail(*args):raise Failure('attempts_exhausted','discovery')
    monkeypatch.setattr(execution,'cov8',fail)
    monkeypatch.setattr(execution,'recover_note',lambda *a:{'status':'ok','final_codes':['A']})
    result=execution.execute('COV8',{'aid':'1_2'},{},None,SimpleNamespace(output=tmp_path),{}, {})
    assert result['general_recovery_used'] and result['final_codes']==['A']


@pytest.mark.parametrize('kind,stage,status',[('attempts_exhausted','triage','coverage_error'),('truncated','discovery','truncated'),('thinking_enabled','discovery','thinking_enabled')])
def test_other_failures_do_not_reset_attempt_budgets(tmp_path,monkeypatch,kind,stage,status):
    atomic_json(tmp_path/'attempts/1_2_a.json',dict(stage=stage,status=status))
    def fail(*args):raise Failure(kind,'Original failure')
    monkeypatch.setattr(execution,'cov8',fail)
    monkeypatch.setattr(execution,'recover_note',lambda *a:(_ for _ in ()).throw(AssertionError('Unexpected recovery')))
    with pytest.raises(Failure):execution.execute('COV8',{'aid':'1_2'},{},None,SimpleNamespace(output=tmp_path),{}, {})

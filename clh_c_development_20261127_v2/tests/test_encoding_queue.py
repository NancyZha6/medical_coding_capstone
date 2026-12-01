import json
from copy import deepcopy
from types import SimpleNamespace
from clh_c_development_20261127_v2.encoding import compact_messages
from clh_c_development_20261127_v2 import queue


def test_all_note_and_rule_strings_preserved_exactly():
    payload={'note':'Keep  two spaces\nand café.',
        'rules':{str(i):{'kind':'test','text':'Rule  with\nspacing'} for i in range(759)},
        'candidates':[{'code':str(i)} for i in range(24)]}
    messages=[{'role':'system','content':'Do not change system text.'},
              {'role':'user','content':json.dumps(payload,ensure_ascii=False)}]
    frozen=deepcopy(messages);encoded=compact_messages(messages)
    assert messages==frozen and encoded[0]==frozen[0]
    assert json.loads(encoded[1]['content'])==payload


def test_queue_orders_depth_arms_without_overlap(tmp_path,monkeypatch):
    for arm in ('C08','C24'):(tmp_path/arm).mkdir()
    calls=[]
    def execute(command,**kwargs):
        calls.append(command[-1])
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(queue.subprocess,'run',execute)
    assert queue.run_queue(tmp_path,['C08','C24'])==0
    assert calls==['C08','C24']


def test_failed_control_blocks_depth_arm(tmp_path,monkeypatch):
    for arm in ('C08','C24'):(tmp_path/arm).mkdir()
    calls=[]
    def execute(command,**kwargs):
        calls.append(command[-1]);return SimpleNamespace(returncode=1)
    monkeypatch.setattr(queue.subprocess,'run',execute)
    assert queue.run_queue(tmp_path,['C08','C24'])==1
    assert calls==['C08']
    state=json.loads((tmp_path/'C24/queue_state.json').read_text())
    assert state=={'status':'blocked','blocked_by':'C08'}

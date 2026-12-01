from types import SimpleNamespace
import pytest
from clh_refinement.data import Failure
from clh_c_full_20261128_v3.pipeline import budgeted_retrieval
from clh_c_full_20261128_v3.run import visible_files
from clh_c_full_20261128_v3.tests.test_pipeline import case,Ref,upstream


def test_context_exception_falls_back_to_next_depth():
    calls=[]
    def plan(messages,desired):
        calls.append(1)
        if len(calls)==1:raise Failure('context_overflow','Too long')
        return {'actual_server_context':65536,'prompt_tokens_preflight':100,'max_tokens':desired}
    client=SimpleNamespace(settings={'initial_output_tokens':4096},plan=plan)
    ref=Ref();_,depth,metadata=budgeted_retrieval(case(),upstream(ref)['audit'],ref,client,'Prompt',24,True)
    assert depth==20 and len(calls)==2
    assert metadata['candidate_depth_trace'][0]['status']=='context_overflow'


def test_all_depths_fail_explicitly_without_truncation():
    calls=[]
    def plan(*args):calls.append(1);raise Failure('context_overflow','Too long')
    client=SimpleNamespace(settings={'initial_output_tokens':4096},plan=plan);ref=Ref()
    with pytest.raises(Failure):budgeted_retrieval(case(),upstream(ref)['audit'],ref,client,'Prompt',24,True)
    assert len(calls)==5


def test_other_errors_do_not_trigger_candidate_changes():
    def plan(*args):raise Failure('model_error','Wrong model')
    client=SimpleNamespace(settings={'initial_output_tokens':4096},plan=plan);ref=Ref()
    with pytest.raises(Failure,match='Wrong model'):budgeted_retrieval(case(),upstream(ref)['audit'],ref,client,'Prompt',24,True)


def test_appledouble_never_read_as_prompt(tmp_path):
    (tmp_path/'discovery.txt').write_text('Real UTF-8 prompt')
    (tmp_path/'._discovery.txt').write_bytes(b'\x00\x05\x16\x07\xa3')
    files=visible_files(tmp_path,'*.txt')
    assert [p.name for p in files]==['discovery.txt']
    assert files[0].read_text()=='Real UTF-8 prompt'

import json

import httpx
import pytest

from clh_refinement.data import atomic_json,Failure
from clh_refinement.run import DEFAULTS
from clh_c_development_20261127_v2.run import Client
from clh_c_development_20261127_v2.pipeline import discovery_schema,validate_discovery
from clh_c_development_20261127_v2.tests.test_pipeline import case


def make_client(tmp_path):
    for name in ('attempts','stages'):(tmp_path/name).mkdir()
    budgets=[]
    def transport(request):
        if request.url.path=='/v1/models':
            return httpx.Response(200,json={'data':[{'id':'qwen38-27b','root':DEFAULTS['expected_model_root'],'max_model_len':65536}]})
        if request.url.path=='/metrics':return httpx.Response(200,text='vllm:num_requests_running 0\nvllm:num_requests_waiting 0\n')
        if request.url.path=='/tokenize':return httpx.Response(200,json={'count':100})
        if request.url.path=='/v1/chat/completions':
            data=json.loads(request.content);budgets.append(data['max_tokens'])
            assert data['temperature']==0 and data['chat_template_kwargs']=={'enable_thinking':False}
            limited=data['max_tokens']==4096
            response={'choices':[{'finish_reason':'length' if limited else 'stop',
                'message':{'content':json.dumps({'concepts':[],'scan_summary':'Whole note'})}}],
                'usage':{'prompt_tokens':100,'completion_tokens':10,'total_tokens':110}}
            return httpx.Response(200,json=response)
        raise AssertionError(str(request.url))
    settings={**DEFAULTS,'initial_output_tokens':4096,'max_output_tokens':8192,'max_attempts':2,'require_compact':False}
    return Client(tmp_path,settings,'frozen',httpx.Client(transport=httpx.MockTransport(transport))),budgets


def test_length_grows_budget_then_successful_cache_avoids_generation(tmp_path):
    client,budgets=make_client(tmp_path);c=case();schema=discovery_schema(c)
    call=lambda:client.call(c['aid'],'discovery',lambda feedback:[{'role':'user','content':'Note'}],schema,
        lambda content:validate_discovery(content,c))
    assert call()['concepts']==[]
    assert budgets==[4096,8192]
    call();assert budgets==[4096,8192]
    client.close()


def test_resume_after_saved_length_uses_larger_budget(tmp_path):
    client,budgets=make_client(tmp_path);c=case()
    atomic_json(tmp_path/'attempts/1_2_discovery_prior.json',dict(aid=c['aid'],stage='discovery',status='truncated',
        max_tokens=4096,actual_server_context=65536,prompt_tokens_preflight=100,config_hash='frozen'))
    result=client.call(c['aid'],'discovery',lambda feedback:[{'role':'user','content':'Note'}],discovery_schema(c),
        lambda content:validate_discovery(content,c))
    assert result['concepts']==[] and budgets==[8192]
    client.close()


@pytest.mark.parametrize('stage',['discovery','controller'])
def test_ambiguous_attempt_stops_before_any_new_request(tmp_path,stage):
    client,budgets=make_client(tmp_path);c=case()
    for i in range(2):
        atomic_json(tmp_path/'attempts'/f'1_2_{stage}_{i}.json',dict(aid=c['aid'],stage=stage,status='in_flight'))
    with pytest.raises(Failure,match='Unconfirmed generation'):
        client.call(c['aid'],stage,lambda f:[],{},lambda c:c)
    assert budgets==[]
    client.close()

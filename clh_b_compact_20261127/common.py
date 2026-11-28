"""Model API checks and unchanged clinical validators; no hardware management."""
import json
from pathlib import Path

from clh_refinement.data import Failure, atomic_json
from clh_refinement_b_20261126.pipeline import Client as B1Client, b1
from clh_refinement_b_20261126.study import sha, release as original_release
from clh_b2_recovery_20261126 import RecoveryClient, recover_note


def release():
    original_release()
    root=Path(__file__).resolve().parent
    data=json.loads((root/'release.json').read_text())
    for name,value in data['sources'].items():
        if sha(root.parent/name)!=value:
            raise Failure('source_changed','Frozen compact experiment source changed: '+name)
    return data


def assert_compact(data):
    config=data.get('vllm_config')
    if not isinstance(config,dict):
        raise Failure('server_format','Expected JSON /server_info?config_format=json; enable VLLM_SERVER_DEV_MODE for the loopback service')
    settings=config.get('structured_outputs_config') or {}
    if settings.get('backend')!='xgrammar' or settings.get('disable_any_whitespace') is not True:
        raise Failure('server_format','B2 requires server backend=xgrammar and disable_any_whitespace=true')
    return settings


class CompactClient(RecoveryClient):
    def __init__(self,output,settings,config_hash,client=None):
        super().__init__(output,{**settings,'initial_output_tokens':16384,
            'max_output_tokens':32768,'max_attempts':2},config_hash,client)

    def connect(self):
        super().connect()
        url=self.settings['base_url'].removesuffix('/v1')
        response=self.client.get(url+'/server_info?config_format=json',timeout=15)
        if response.status_code!=200:
            raise Failure('server_format','B2 server configuration endpoint unavailable; no generation sent')
        settings=assert_compact(response.json())
        metrics=self.client.get(url+'/metrics',timeout=15)
        metrics.raise_for_status()
        queues=[float(line.split()[-1]) for line in metrics.text.splitlines()
            if line.startswith(('vllm:num_requests_running','vllm:num_requests_waiting'))]
        if len(queues)<2 or any(queues):
            raise Failure('server_busy','B2 API has active or unconfirmed requests; inspect before resuming')
        atomic_json(self.output/'server_structured_outputs.json',settings)

    def plan(self,messages,desired):
        return {**super().plan(messages,desired),'server_json_backend':'xgrammar',
            'server_disable_any_whitespace':True}


def b2(case,upstream,reference,client):
    result=recover_note(case,upstream,reference,client,False)
    result.update(execution_policy='compact_json_bounded_evidence_20261127')
    return result

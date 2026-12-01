"""Prepare and run development-only C24/COV8; API-only, no service management."""
import argparse
from copy import deepcopy
import fcntl
import hashlib
import json
import os
from pathlib import Path
import time
import uuid

from clh_refinement.data import Failure,atomic_json,digest
from clh_refinement.client import now,usage_summary
from clh_refinement.run import load_record
from clh_refinement_b_20261126.study import load_study,release as old_release
from clh_refinement_b_20261126.pipeline import Client as B1Client
from clh_refinement_b_20261126.retrieval import Retriever
from clh_b_compact_20261127.common import assert_compact
from clh_refinement.protocol import routed_tools,controller_messages
from .pipeline import c08,c24,cov8,discovery_messages,budgeted_retrieval
from .encoding import compact_messages

ROOT=Path(__file__).resolve().parent
PROJECT=ROOT.parent
PROTOCOL=PROJECT/'experiments/clh_c_full_20261128_v3/protocol.json'
DEFAULT_STUDY=Path('/scratch/yz705/clh_b1_b2_wXz91k1l/development')
ARMS=('C08','C24','COV8')
FATAL={'ambiguous_request','invalid_checkpoint','transport_error','http_error','model_error',
       'thinking_enabled','context_configuration','server_format','server_busy'}


def read(path):return json.loads(path.read_text())
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def visible_files(directory,pattern):
    return sorted(p for p in directory.glob(pattern) if p.is_file() and not p.name.startswith('.'))


def sources():
    old_release()
    from clh_c_development_20261127_v2.run import sources as pilot_sources
    pilot_sources()
    paths=visible_files(ROOT,'*.py')+visible_files(ROOT/'prompts','*.txt')+[PROTOCOL,PROJECT/'run_clh_c_full_20261128_v3.sh']
    actual={str(p.relative_to(PROJECT)):sha(p) for p in sorted(paths)}
    expected=read(ROOT/'release.json')['sources']
    if actual!=expected:raise Failure('source_changed','C release does not match the installed code/prompts/protocol')
    return actual


def select(cases,cohort):
    if any(c['split']!='development' for c in cases.values()):raise Failure('scope','Development only')
    counts=(len(cases),len({c['hadm_id'] for c in cases.values()}),len({c['subject_id'] for c in cases.values()}))
    if counts!=(355,183,178):raise Failure('scope','Expected full frozen development cohort')
    patients=sorted({c['subject_id'] for c in cases.values()},key=lambda p:
        hashlib.sha256(('CLH_C_DEV_PILOT_20261127|'+p).encode()).hexdigest())
    selected=set(patients if cohort=='full' else patients[:30])
    return {a:c for a,c in sorted(cases.items()) if c['subject_id'] in selected}


class Client(B1Client):
    def call(self,aid,stage,make_messages,schema,validator):
        old=self.settings
        cached=(self.output/'stages'/f'{aid}_{stage}.json').exists()
        print(json.dumps({'aid':aid,'stage':stage,'status':'loading_cache' if cached else 'starting'}),flush=True)
        prior=[read(p) for p in (self.output/'attempts').glob(f'{aid}_{stage}_*.json')] if not cached else []
        if any(r.get('status') in {'in_flight','transport_error'} for r in prior):
            raise Failure('ambiguous_request','Unconfirmed generation exists; inspect before resuming')
        if stage!='controller' and not cached:
            limited=[r for r in prior if r.get('status')=='truncated']
            if limited:
                last=max(limited,key=lambda r:r['max_tokens'])
                cap=min(old['max_output_tokens'],last['actual_server_context']-last['prompt_tokens_preflight']-64)
                if last['max_tokens']>=cap:raise Failure('truncated','Saved response exhausted the feasible output budget')
                self.settings={**old,'initial_output_tokens':min(cap,last['max_tokens']*2)}
        try:
            result=super().call(aid,stage,make_messages,schema,validator)
            print(json.dumps({'aid':aid,'stage':stage,'status':'validated','reused_stage':cached}),flush=True)
            return result
        finally:self.settings=old

    def connect(self):
        super().connect()
        url=self.settings['base_url'].removesuffix('/v1')
        if self.settings['require_compact']:
            response=self.client.get(url+'/server_info?config_format=json',timeout=15)
            if response.status_code!=200:raise Failure('server_format','Compact server configuration unavailable')
            atomic_json(self.output/'server_structured_outputs.json',assert_compact(response.json()))
        response=self.client.get(url+'/metrics',timeout=15);response.raise_for_status()
        queues=[float(line.split()[-1]) for line in response.text.splitlines()
                if line.startswith(('vllm:num_requests_running','vllm:num_requests_waiting'))]
        if len(queues)<2 or any(queues):raise Failure('server_busy','API has active/unconfirmed requests; inspect first')


def prepare(args):
    source=args.source_study.resolve();old,cases,_,_=load_study(source)
    selected=select(cases,args.cohort);upstream={};snapshots={}
    for p in (source/'config.json',source/'runtime_cases.json',source/'b1/config.json',source/'controller_prompt.txt'):
        snapshots[str(p)]=sha(p)
    branch=read(source/'b1/config.json')
    for aid,case in selected.items():
        p=source/'b1/records'/f'{aid}.json';snapshots[str(p)]=sha(p)
        row=load_record(p,digest(branch),digest(case))
        if row['status']!='ok':raise Failure('upstream','Requires completed B1 records')
        allowed={'aid','note_id','hadm_id','subject_id','split','notes','predicted_codes'}
        if set(case)!=allowed:raise Failure('scope','Unexpected runtime field; gold is forbidden')
        upstream[aid]=row
    root=args.output_dir.resolve()
    if root.exists() and any(root.iterdir()):raise Failure('output','Prepare requires a fresh empty directory')
    prompts={p.stem:p.read_text(encoding='utf-8') for p in visible_files(ROOT/'prompts','*.txt')}
    prompts['controller']=(source/'controller_prompt.txt').read_text()
    identities={};configs={}
    for arm,url in [('C08',args.c08_url),('C24',args.c24_url),('COV8',args.cov8_url)]:
        if not url.startswith('http://127.0.0.1:') or not url.endswith('/v1'):
            raise Failure('endpoint','Use explicit loopback API endpoints ending in /v1')
        settings={**branch['settings'],'base_url':url,'require_compact':arm=='COV8'}
        if arm=='COV8':settings.update(initial_output_tokens=4096,max_output_tokens=8192,max_attempts=2)
        policy=({'requested_depth':24,'fallback_depths':[24,20,16,12,8],
                 'reserve':'initial_output_tokens + 64 safety + 256 margin',
                 'selection':'largest candidate depth that fits; no clinical input or rule removal'}
                if arm=='C24' else {'requested_depth':8,'fallback_depths':[8],
                 'reserve':'initial_output_tokens + 64 safety + 256 margin',
                 'selection':'fixed candidate depth'})
        identities[arm]=dict(arm=arm,settings=settings,sources=sources(),reference=old['official_reference'],
            prompt_hash=digest(prompts),generation=dict(temperature=0,top_p=1,seed=1,enable_thinking=False),
            candidate_depth_policy=policy)
        configs[arm]={'method':'clh_c_full_20261128_v3','identity':identities[arm],
            'cohort':args.cohort,'case_hash':digest(selected),'upstream_hash':digest(upstream),
            'source_study':str(source),'source_fingerprints':snapshots,'pilot_source':None,
            'pilot_fingerprints':{},
            'gold_in_runtime':False}
    if args.cohort!='full' or not args.reuse_pilot or not args.pilot_recovery:
        raise Failure('scope','Full development requires the completed v2 pilot and recovery')
    from .promotion import promote
    reused=promote(configs,selected,upstream,prompts,args.reuse_pilot.resolve(),args.pilot_recovery.resolve(),read,sha)
    expected_pilot=set(select(selected,'pilot'))
    if any(set(r)!=expected_pilot for r in reused.values()):raise Failure('reuse','Pilot patient selection differs')
    root.mkdir(parents=True,exist_ok=True)
    atomic_json(root/'runtime_cases.json',selected);atomic_json(root/'upstream_B1.json',upstream)
    atomic_json(root/'prompts.json',prompts)
    for arm,config in configs.items():
        folder=root/arm
        for name in ('records','attempts','stages','sessions'):(folder/name).mkdir(parents=True,exist_ok=True)
        atomic_json(folder/'config.json',config)
        for aid,record in reused[arm].items():
            copied={**record,'reused_pilot_record_hash':record['record_hash']}
            save(folder,config,selected[aid],copied)
    print(json.dumps({'study':str(root),'cohort':args.cohort,'notes':len(selected),
        'patients':len({c['subject_id'] for c in selected.values()}),'new_model_requests':0,
        'pilot_records_reused':{a:len(r) for a,r in reused.items()}},indent=2))


def load(root,arm):
    config=read(root/arm/'config.json');cases=read(root/'runtime_cases.json')
    upstream=read(root/'upstream_B1.json');prompts=read(root/'prompts.json')
    ident=config['identity']
    if config['method']!='clh_c_full_20261128_v3' or ident['arm']!=arm or ident['sources']!=sources():
        raise Failure('source_changed','C experiment source/configuration changed')
    if digest(cases)!=config['case_hash'] or digest(upstream)!=config['upstream_hash'] or digest(prompts)!=ident['prompt_hash']:
        raise Failure('invalid_checkpoint','Prepared input/prompt changed')
    for p,h in {**config['source_fingerprints'],**config['pilot_fingerprints']}.items():
        if sha(Path(p))!=h:raise Failure('source_changed','Frozen B1 input changed')
    if any(c['split']!='development' for c in cases.values()):raise Failure('scope','Development only')
    return config,cases,upstream,prompts


def save(folder,config,case,row):
    row={k:v for k,v in row.items() if k!='record_hash'}
    row.update(aid=case['aid'],config_hash=digest(config),input_hash=digest(case))
    row['record_hash']=digest(row);atomic_json(folder/'records'/f'{case["aid"]}.json',row)


def summarize(root,arm,config,cases):
    folder=root/arm;records={}
    for aid,case in cases.items():
        p=folder/'records'/f'{aid}.json'
        if p.exists():records[aid]=load_record(p,digest(config),digest(case))
    sessions=[read(p) for p in (folder/'sessions').glob('*.json')]
    result={'arm':arm,'selected_notes':len(cases),'successful_notes':sum(r['status']=='ok' for r in records.values()),
        'failed_notes':sum(r['status']!='ok' for r in records.values()),'not_run':len(cases)-len(records),
        'pilot_records_reused':sum('reused_pilot_record_hash' in r for r in records.values()),
        'B1_decisions_reused':sum(r.get('decision_reused',False) for r in records.values()),
        'effective_candidate_depth_counts':dict(__import__('collections').Counter(str(r['candidate_limit']) for r in records.values() if r.get('candidate_limit') is not None)),
        'applied_changes':sum(c.get('applied',False) for r in records.values() for c in r.get('changes',[])),
        'discovered_concepts':sum(len(r.get('discovery',{}).get('concepts',[])) for r in records.values()),
        'prioritized_concepts':sum(len(r.get('triage',{}).get('priority_ids',[])) for r in records.values()),
        'capped_concepts':sum(len(r.get('capped_concept_ids',[])) for r in records.values()),
        'worker_wall_seconds':sum(s.get('wall_seconds',0) for s in sessions if s.get('mode')=='inference'),
        'preflight_wall_seconds':sum(s.get('wall_seconds',0) for s in sessions if s.get('mode')=='preflight'),
        'unfinished_sessions':sum('finished_utc' not in s for s in sessions),**usage_summary(folder),
        'scope':'New current-directory expenditure only; evaluator separately includes pilot and shared historical stages.'}
    atomic_json(folder/'summary.json',result);return result


def run(root,arm,preflight=False,retry_failed=False):
    folder=root/arm;handle=(folder/'.lock').open('a')
    fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
    config,cases,upstream,prompts=load(root,arm);reference=Retriever()
    client=Client(folder,config['identity']['settings'],digest(config))
    session={'started_utc':now(),'mode':'preflight' if preflight else 'inference'}
    session_path=folder/'sessions'/f'{uuid.uuid4().hex}.json';atomic_json(session_path,session)
    started=time.monotonic();consecutive=0;stopped=None;plans=[]
    try:
        client.connect()
        for aid,case in cases.items():
            p=folder/'records'/f'{aid}.json'
            if p.exists():
                existing=load_record(p,digest(config),digest(case))
                if existing['status']=='ok':continue
                if not preflight and not retry_failed:raise Failure('inspect_failure','Saved failure requires inspection and --retry-failed')
                if not preflight:atomic_json(folder/'failure_history'/f'{aid}_{uuid.uuid4().hex}.json',existing)
            if preflight:
                if arm in {'C08','C24'}:
                    work={**case,'predicted_codes':reference.valid_only(case['predicted_codes'])}
                    audit=upstream[aid]['audit']
                    requested=8 if arm=='C08' else 24
                    tools,effective,plan=budgeted_retrieval(
                        work,audit,reference,client,prompts['controller'],requested,adaptive=(arm=='C24'))
                    plans.append({'aid':aid,'requested_candidate_limit':requested,
                        'effective_candidate_limit':effective,**plan})
                    continue
                else:messages=discovery_messages(case,prompts['discovery'])
                plans.append({'aid':aid,**client.plan(messages,client.settings['initial_output_tokens'])})
                continue
            try:
                from .execution import execute
                row=execute(arm,case,upstream[aid],reference,client,prompts,config)
            except Failure as exc:
                row={'status':'fallback_after_failure','error_kind':exc.kind,'error':str(exc),
                     'final_codes':upstream[aid]['final_codes'],'changes':[],'fallback_to_B1':True}
                consecutive+=1
                if exc.kind in FATAL or consecutive>=2:stopped=exc.kind
            else:consecutive=0
            save(folder,config,case,row)
            print(json.dumps({'aid':aid,'status':row['status'],'error_kind':row.get('error_kind'),
                'applied_changes':sum(c.get('applied',False) for c in row.get('changes',[]))}),flush=True)
            summarize(root,arm,config,cases)
            if stopped:break
    except (Exception,KeyboardInterrupt) as exc:
        stopped=getattr(exc,'kind',type(exc).__name__);session['error']=str(exc)
        print(json.dumps({'stopped':stopped,'error':str(exc)}),flush=True)
    finally:
        client.close();session.update(finished_utc=now(),wall_seconds=time.monotonic()-started,stopped=stopped)
        atomic_json(session_path,session)
        result=summarize(root,arm,config,cases)
        handle.close()
    if preflight:
        report={'static_requests':plans,'stopped':stopped,'new_model_requests':0,
            'config_hash':digest(config),
            'scope':'C24 Controller requests or COV8 discovery requests only. Dependent COV8 requests are checked dynamically before every generation.'}
        atomic_json(folder/'preflight.json',report)
        print(json.dumps({'preflight_requests':len(plans),'stopped':stopped,'new_model_requests':0},indent=2))
        return int(stopped is not None)
    print(json.dumps(result,indent=2))
    return int(stopped is not None or result['failed_notes'] or result['not_run'] or not result['accounting_complete'])


def main():
    os.umask(0o077)
    p=argparse.ArgumentParser(description=__doc__);commands=p.add_subparsers(dest='command',required=True)
    prepare_parser=commands.add_parser('prepare')
    prepare_parser.add_argument('--source-study',type=Path,default=DEFAULT_STUDY)
    prepare_parser.add_argument('--output-dir',type=Path,required=True)
    prepare_parser.add_argument('--cohort',choices=['full'],default='full')
    prepare_parser.add_argument('--reuse-pilot',type=Path,default=Path('/scratch/yz705/clh_c_v2_pilot_koglbf1J'))
    prepare_parser.add_argument('--pilot-recovery',type=Path,default=Path('/scratch/yz705/clh_c_v2_recovery_W4uqgqQj'))
    prepare_parser.add_argument('--c08-url',default='http://127.0.0.1:6546/v1')
    prepare_parser.add_argument('--c24-url',default='http://127.0.0.1:6548/v1')
    prepare_parser.add_argument('--cov8-url',default='http://127.0.0.1:6547/v1')
    worker=commands.add_parser('worker');worker.add_argument('--study-dir',type=Path,required=True)
    worker.add_argument('--arm',choices=ARMS,required=True)
    worker.add_argument('--preflight',action='store_true');worker.add_argument('--retry-failed',action='store_true')
    args=p.parse_args()
    if args.command=='prepare':prepare(args);return 0
    return run(args.study_dir.resolve(),args.arm,args.preflight,args.retry_failed)


if __name__=='__main__':raise SystemExit(main())

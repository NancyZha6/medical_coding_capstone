"""Prepare frozen validation audits; stream B1 Controller to compact B2 checks."""
from copy import deepcopy
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import time
import uuid

from clh_refinement.data import Failure, atomic_json, digest, prepare, prediction_projection
from clh_refinement.client import now, usage_summary
from clh_refinement.run import load_record, DEFAULTS as V1_DEFAULTS
from clh_refinement_recovery.core import deduplicate_audit
from . import METHOD
from clh_refinement_b_20261126.retrieval import Retriever
from .common import B1Client, CompactClient, b1, b2
from clh_refinement_b_20261126 import evidence

ROOT=Path(__file__).resolve().parent;PROJECT=ROOT.parent
INPUTS={
 'predictions':'/PHShome/yz705/research/codeseeker/experiments/agentic-system/mdace-qwen-structured-qwen_structured_full_YT4o2aC3/e3b8eddc158d36b5b5619e764aa60ecc/assign_responses.json',
 'notes':'/scratch/yz705/projects/CLH_reproduction/data/mdace/processed/mdace_notes.parquet',
 'manifest':'/scratch/yz705/mdace_identifier_manifest_20261109_200102/identifier_manifest_patient60_20_20_seed1.csv'}
V1_VIEW='/scratch/yz705/clh_refinement_validation_v1_2NOiN8r1/recovery/combined_canonical'
V1_LEDGERS=[]

def default_ledgers(view):
    recovery=Path(view).parent
    config=json.loads((recovery/'config.json').read_text())
    return [Path(config['base_dir']), recovery]
FATAL={'ambiguous_request','invalid_checkpoint','transport_error','http_error','model_error','thinking_enabled','context_configuration','evidence_attempt_exhausted','server_format','server_busy'}
BASELINE_HASH='391912ede4634263d9bc328f9667817854d48a3413fb3ac0020ffbc9a685d2e6'
MANIFEST_HASH='6f3f7c7439cdfef0fffcc69183225cf1dfc98acaa8ab0720fd3be1d13ee2e7b0'
EXPECTED_COHORT=(121,59,59)


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def release():
    data=json.loads((ROOT/'release.json').read_text())
    if data.get('method')!=METHOD:raise Failure('source_changed','Wrong B experiment release')
    for name,value in data['sources'].items():
        if sha(PROJECT/name)!=value:raise Failure('source_changed','Frozen code/reference changed: '+name)
    return data


def shared_cost(ledgers, aids):
    totals={'prompt_tokens':0,'completion_tokens':0,'total_tokens':0};seconds=0.;seen={};covered=set();count=0
    for root in ledgers:
        if not (root/'config.json').is_file():raise Failure('audit_provenance','Missing original V1 audit ledger '+str(root))
        for path in (root/'attempts').glob('*.json'):
            a=json.loads(path.read_text())
            if a.get('stage')!='audit' or a.get('aid') not in aids or not a.get('inference_sent'):continue
            identity=a.get('attempt_id',path.name)
            if identity in seen:
                if seen[identity]!=digest(a):raise Failure('audit_accounting','Conflicting duplicate original attempt')
                continue
            seen[identity]=digest(a);covered.add(a['aid']);usage=a.get('usage')
            if a['status'] in {'in_flight','transport_error'} or not usage or any(type(usage.get(k)) is not int for k in totals):
                raise Failure('audit_accounting','Original shared Auditor has unconfirmed/missing usage')
            for k in totals:totals[k]+=usage[k]
            seconds+=a.get('elapsed_seconds',0);count+=1
    if covered!=set(aids):raise Failure('audit_accounting','Selected notes are missing original recorded audit requests')
    return {'tokens_all_original_audit_attempts':totals,'recorded_audit_request_seconds':seconds,
            'recorded_attempts':count,'scope':'Reused historical V1 audit only, including recorded failed audit attempts; no old Controller or baseline CLH costs'}


def prepare_study(args):
    frozen=release();ref=Retriever()
    if not args.all_notes:raise Failure("cohort","Validation requires --all-notes")
    if not args.audit_ledgers:args.audit_ledgers=default_ledgers(args.audit_view)
    settings={**V1_DEFAULTS,**{k:str(getattr(args,k).resolve()) for k in INPUTS},
              'split':'validation','all_notes':args.all_notes,'limit':2,'aids':None}
    if digest(prediction_projection(settings['predictions']))!=BASELINE_HASH:
        raise Failure('baseline_changed','Expected the frozen Qwen thinking-disabled CLH baseline')
    if sha(settings['manifest'])!=MANIFEST_HASH:
        raise Failure('manifest_changed','Expected the fixed patient manifest')
    cases,cohort=prepare(settings)
    if args.all_notes and (len(cases),cohort['selected_admissions'],cohort['selected_patients'])!=EXPECTED_COHORT:
        raise Failure('cohort','Expected full validation 121/59/59')
    view=args.audit_view.resolve();old=json.loads((view/'config.json').read_text())
    if old['settings']['split']!='validation' or old['method']!='clh_refinement_combined_format_only_evaluation_view_v1':
        raise Failure('audit_provenance','Use the frozen complete V1 validation view')
    source_config=json.loads((args.audit_ledgers[0]/'config.json').read_text())
    source_prompts={k:(PROJECT/'clh_refinement/prompts'/f'{k}.txt').read_text() for k in ('auditor','controller')}
    if (old.get('base_config_hash')!=digest(source_config) or source_config.get('prompt_hash')!=digest(source_prompts)
        or source_config.get('generation')!={'temperature':0,'top_p':1,'seed':1,'enable_thinking':False}
        or any(source_config['settings'][k]!=settings[k] for k in ('model','expected_model_root'))
        or old.get('official_reference')!=ref.manifest):
        raise Failure('audit_provenance','V1 audit source/prompt/generation differs')
    original_cases=json.loads((view/'runtime_cases.json').read_text());audits={};provenance={}
    for aid,case in cases.items():
        other=original_cases.get(aid)
        if not other or digest(case['notes'])!=digest(other['notes']) or any(case[k]!=other[k] for k in ('note_id','hadm_id','subject_id','split')):
            raise Failure('audit_provenance','V1 and new note inputs differ')
        canon=lambda x:__import__('clh_refinement_v2a_r1.reference',fromlist=['canonical_codes']).canonical_codes(x,ref.bank)
        if canon(case['predicted_codes'])!=canon(other['predicted_codes']):raise Failure('audit_provenance','V1 baseline differs')
        record=load_record(view/'records'/f'{aid}.json',digest(old),digest(other))
        if record['status']!='ok' or record.get('audit') is None:raise Failure('audit_provenance','Requires a successful original V1 audit')
        raw=deepcopy(record['audit'])
        # Known-code decimal formatting only; never change clinical decisions or text.
        coverage={}
        for code,value in raw['coverage'].items():
            key=canon([code])[0]
            if key in coverage:raise Failure('audit_provenance','Ambiguous coverage alias')
            coverage[key]=value
        raw['coverage']=coverage
        for issue in raw['issues']:issue['affected_codes']=canon(issue['affected_codes'])
        case['predicted_codes']=canon(case['predicted_codes'])
        work={**case,'predicted_codes':ref.valid_only(case['predicted_codes'])}
        audits[aid],normalizations=deduplicate_audit(json.dumps(raw),work)
        provenance[aid]={'source_record_hash':record['record_hash'],'source_config_hash':digest(old),
            'runtime_case_hash':digest(case),'normalizations':normalizations,
            'source':'Frozen V1 audit only; final predictions, gold and past error analyses are not projected'}
    costs=shared_cost([p.resolve() for p in args.audit_ledgers],set(cases))
    prompts={'auditor':(PROJECT/'clh_refinement/prompts/auditor.txt').read_text(),
             'controller':(PROJECT/'clh_refinement/prompts/controller.txt').read_text(),'evidence':evidence.SYSTEM}
    config={'method':METHOD,'settings':settings,'cohort':cohort,'aids':list(cases),'audit_view':str(view),
        'audit_ledgers':[str(p.resolve()) for p in args.audit_ledgers],
        'input_hashes':{a:digest(c) for a,c in cases.items()},'audits_hash':digest(audits),
        'audit_cost_hash':digest(costs),'audit_provenance_hash':digest(provenance),
        'prompt_hash':digest(prompts),'sources':frozen['sources'],'official_reference':ref.manifest,
        'generation':{'temperature':0,'top_p':1,'seed':1,'enable_thinking':False},'gold_in_runtime':False,'b2_generation':{'initial_output_tokens':16384,'max_output_tokens':32768,'max_attempts_per_batch':2,'backend':'xgrammar','disable_any_whitespace':True},
        'endpoints':{'b1':args.b1_url.rstrip('/'),'b2':args.b2_url.rstrip('/')},
        'policy':{'audit':'Validated frozen V1 audit reuse, same note/baseline/prompt; no synthetic API stage',
            'b1':'V1 Controller/rules + fixed new retrieval; 8 candidates',
            'b2':'Same evidence prompt/schema/validator; compact server JSON; bounded adaptive evidence batches',
            'rounds':1,'split':'validation only; development/test not supported',
            'failure':'Explicit original-baseline fallback; ambiguous/failed evidence requests are not duplicated'}}
    root=args.study_dir.resolve()
    if root.exists() and any(root.iterdir()):raise Failure('output_location','Prepare requires a fresh empty study directory')
    root.mkdir(parents=True,exist_ok=True)
    atomic_json(root/'config.json',config);atomic_json(root/'runtime_cases.json',cases)
    atomic_json(root/'audit_cache.json',audits);atomic_json(root/'audit_provenance.json',provenance)
    atomic_json(root/'shared_audit_cost.json',costs)
    for key,text in prompts.items():(root/f'{key}_prompt.txt').write_text(text)
    for variant in ('b1','b2'):
        folder=root/variant;folder.mkdir()
        branch={**config,'method':METHOD+'_'+variant,'branch':variant,
                'settings':{**settings,'base_url':config['endpoints'][variant]}}
        atomic_json(folder/'config.json',branch);atomic_json(folder/'runtime_cases.json',cases)
        for name in ('records','attempts','stages','sessions'):(folder/name).mkdir()
    print(json.dumps({'study':str(root),'cohort':cohort,'reused_audits':len(audits),
        'new_api_requests':0,'shared_audit_cost':costs},indent=2))


def load_study(root):
    frozen=release();config=json.loads((root/'config.json').read_text())
    if config.get('method')!=METHOD or config['sources']!=frozen['sources']:raise Failure('source_changed','Study release differs')
    cases=json.loads((root/'runtime_cases.json').read_text());audits=json.loads((root/'audit_cache.json').read_text())
    if digest(audits)!=config['audits_hash'] or set(cases)!=set(config['aids']) or any(digest(c)!=config['input_hashes'][a] or c['split']!='validation' for a,c in cases.items()):
        raise Failure('invalid_checkpoint','Shared cases/audits changed')
    if digest(json.loads((root/'shared_audit_cost.json').read_text()))!=config['audit_cost_hash'] or digest(json.loads((root/'audit_provenance.json').read_text()))!=config['audit_provenance_hash']:
        raise Failure('invalid_checkpoint','Shared audit cost/provenance changed')
    prompts={k:(root/f'{k}_prompt.txt').read_text() for k in ('auditor','controller','evidence')}
    if digest(prompts)!=config['prompt_hash']:raise Failure('source_changed','Prompt snapshot changed')
    return config,cases,audits,prompts


def branch_records(root, variant, config, cases):
    folder=root/variant
    return {a:load_record(folder/'records'/f'{a}.json',digest(config),digest(case)) for a,case in cases.items()
            if (folder/'records'/f'{a}.json').exists()}


def summarize(root, variant, config, cases):
    folder=root/variant;records=branch_records(root,variant,config,cases)
    usage=usage_summary(folder);sessions=[json.loads(p.read_text()) for p in (folder/'sessions').glob('*.json')]
    shared=json.loads((root/'shared_audit_cost.json').read_text())
    historical=shared['tokens_all_original_audit_attempts']
    own=usage['recorded_api_tokens_all_attempts']
    b1_cost=usage_summary(root/'b1')['recorded_api_tokens_all_attempts'] if variant=='b2' else {k:0 for k in own}
    summary={'method':config['method'],'branch':variant,'cohort':config['cohort'],
        'completed_notes':sum(r['status']=='ok' for r in records.values()),
        'failed_or_incomplete':len(cases)-sum(r['status']=='ok' for r in records.values()),
        'applied_changes':sum(c.get('applied',False) for r in records.values() for c in r.get('changes',[])),
        **usage,'new_api_tokens_all_attempts':own,'reused_shared_audit_tokens':historical,
        'reused_b1_controller_tokens':b1_cost,
        'attributable_refinement_tokens':{k:own[k]+historical[k]+b1_cost[k] for k in own},
        'new_worker_wall_seconds':sum(s.get('wall_seconds',0) for s in sessions),
        'upstream_wait_seconds':sum(s.get('upstream_wait_seconds',0) for s in sessions),
        'new_active_worker_seconds':sum(s.get('wall_seconds',0)-s.get('upstream_wait_seconds',0) for s in sessions),
        'unfinished_sessions':sum('finished_utc' not in s for s in sessions),
        'shared_audit_recorded_request_seconds':shared['recorded_audit_request_seconds'],
        'time_scope':'Worker wall and active time reported separately; historical audit API time is not a newly measured end-to-end wall time',
        'gold_in_runtime':False}
    atomic_json(folder/'summary.json',summary)
    atomic_json(folder/'predictions.json',[{**{k:c[k] for k in ('aid','note_id','hadm_id','subject_id','split')},
        'output':records[a]['final_codes'] if a in records else c['predicted_codes'],
        'status':records[a]['status'] if a in records else 'not_run'} for a,c in cases.items()])
    return summary


def worker(args):
    root=args.study_dir.resolve();study,cases,audits,prompts=load_study(root)
    variant=args.variant;folder=root/variant;config=json.loads((folder/'config.json').read_text())
    if config!={**study,'method':METHOD+'_'+variant,'branch':variant,'settings':{**study['settings'],'base_url':study['endpoints'][variant]}}:
        raise Failure('configuration_changed','Branch configuration differs')
    with (folder/'.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        existing=branch_records(root,variant,config,cases)
        if any(r['status']!='ok' for r in existing.values()):raise Failure('inspect_failure','Existing failed note requires inspection; no unlimited retry')
        if len(existing)==len(cases):print(json.dumps(summarize(root,variant,config,cases),indent=2));return 0
        ref=Retriever();client=(B1Client if variant=='b1' else CompactClient)(folder,config['settings'],digest(config))
        producer_path=folder/'producer_state.json'
        state={'status':'running','pid':os.getpid(),'config_hash':digest(config),'started_utc':now()}
        atomic_json(producer_path,state)
        session={'started_utc':now(),'mode':'inference','upstream_wait_seconds':0.}
        session_path=folder/'sessions'/f'{uuid.uuid4().hex}.json';atomic_json(session_path,session)
        started=time.monotonic();last_ready=started;stopped=None;failed=0
        try:
            client.connect()
            while len(existing)<len(cases):
                progressed=False
                upstream_config=json.loads((root/'b1/config.json').read_text())
                for aid,case in cases.items():
                    if aid in existing:continue
                    upstream_path=root/'b1/records'/f'{aid}.json'
                    if variant=='b2' and not upstream_path.exists():continue
                    progressed=True;last_ready=time.monotonic()
                    try:
                        if variant=='b1':result=b1(case,audits[aid],ref,client,prompts['controller'])
                        else:
                            upstream=load_record(upstream_path,digest(upstream_config),digest(case))
                            if upstream['status']!='ok':raise Failure('upstream_failed','B1 did not complete this note')
                            result=b2(case,upstream,ref,client)
                    except Failure as exc:
                        if exc.kind in {'ambiguous_request','invalid_checkpoint'}:raise
                        result={'status':'fallback_after_failure','error_kind':exc.kind,'error':str(exc),
                                'final_codes':case['predicted_codes'],'changes':[]}
                        failed+=1
                        if exc.kind in FATAL or failed>=3:stopped=exc.kind
                    row={k:v for k,v in result.items() if k not in {'record_hash','config_hash','input_hash'}}
                    row.update(aid=aid,config_hash=digest(config),input_hash=digest(case));row['record_hash']=digest(row)
                    atomic_json(folder/'records'/f'{aid}.json',row);existing[aid]=row
                    print(json.dumps({'branch':variant,'aid':aid,'status':row['status'],
                        'applied_changes':sum(c.get('applied',False) for c in row['changes']),
                        'error_kind':row.get('error_kind')}),flush=True)
                    summarize(root,variant,config,cases)
                    if stopped:break
                if stopped:break
                if progressed:continue
                if not args.follow:raise Failure('upstream_pending','B1 notes not ready; run B1 or use --follow')
                p=root/'b1/producer_state.json'
                if p.exists():
                    state_b1=json.loads(p.read_text())
                    if state_b1['status']!='running':raise Failure('upstream_stopped','B1 ended before all source notes became available')
                    try:os.kill(state_b1['pid'],0)
                    except ProcessLookupError:raise Failure('upstream_stopped','B1 process is no longer running')
                if time.monotonic()-last_ready>7200:raise Failure('upstream_timeout','No new B1 record for two hours; inspect producer')
                waited=time.monotonic();time.sleep(1);session['upstream_wait_seconds']+=time.monotonic()-waited
        except KeyboardInterrupt:
            stopped='interrupted';session['error']='Worker interrupted; inspect any in-flight attempt before resuming'
            print(json.dumps({'stopped':stopped,'error':session['error']}),flush=True)
        except Exception as exc:
            stopped=getattr(exc,'kind',type(exc).__name__);session['error']=str(exc)
            print(json.dumps({'stopped':stopped,'error':str(exc)}),flush=True)
        finally:
            client.close();session.update(finished_utc=now(),wall_seconds=time.monotonic()-started,stopped=stopped)
            atomic_json(session_path,session)
            state.update(status='failed' if stopped or failed else 'completed',finished_utc=now());atomic_json(producer_path,state)
            summary=summarize(root,variant,config,cases)
        print(json.dumps(summary,indent=2))
        return int(bool(stopped or summary['failed_or_incomplete'] or not summary['accounting_complete']))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['prepare','worker','evaluate'])
    p.add_argument('--study-dir',type=Path,required=True)
    p.add_argument('--variant',choices=['b1','b2'])
    p.add_argument('--follow',action='store_true')
    p.add_argument('--all-notes',action='store_true')
    p.add_argument('--audit-view',type=Path,default=Path(V1_VIEW))
    p.add_argument('--audit-ledgers',nargs='+',type=Path,default=[Path(x) for x in V1_LEDGERS])
    p.add_argument('--b1-url',default='http://127.0.0.1:6546/v1')
    p.add_argument('--b2-url',default='http://127.0.0.1:6547/v1')
    for k,v in INPUTS.items():p.add_argument('--'+k,type=Path,default=Path(v))
    a=p.parse_args();os.umask(0o077)
    if a.action=='prepare':prepare_study(a);return 0
    if a.action=='worker':
        if not a.variant:p.error('--variant is required for worker')
        return worker(a)
    from .evaluation import evaluate_validation
    return evaluate_validation(a.study_dir.resolve(),PROJECT)


if __name__=='__main__':raise SystemExit(main())

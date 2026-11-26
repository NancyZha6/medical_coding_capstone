"""Candidate A development runner. New method, prompts, stages and output namespace."""
import argparse
from collections import Counter
import fcntl
import json
import os
from pathlib import Path
import platform
import time
import uuid

import httpx
import clh_refinement
import gold_error_analysis
from clh_refinement.data import Failure, atomic_json, digest, prepare
from clh_refinement.run import load_record, summarize as base_summarize
from clh_refinement.protocol import audit_messages
from . import METHOD
from .client import ModelClient, now
from .pipeline import refine, runtime_case
from .reference import OfficialRetriever

ROOT=Path(__file__).resolve().parent
DEFAULTS={'predictions':None,'notes':None,'manifest':None,'split':'development',
    'mode':'controlled','validity_policy':'drop','limit':2,'all_notes':False,'aids':None,
    'expected_baseline_notes':560,'base_url':'http://127.0.0.1:6546/v1','model':'qwen38-27b',
    'expected_model_root':'/netapp3/raw_data3/share/llm_public_host/Qwen3.8-27B',
    'minimum_server_context':65536,'initial_output_tokens':4096,'max_output_tokens':30000,
    'min_output_tokens':2048,'max_attempts':4,'controller_output_tokens':16384,
    'verifier_output_tokens':16384,'timeout':1800.0,'candidate_limit':8,'max_failed_notes':3}


def arguments():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output-dir',type=Path,required=True)
    for key,default in DEFAULTS.items():
        name='--'+key.replace('_','-')
        if key=='all_notes':p.add_argument(name,action='store_true',default=None)
        elif key=='aids':p.add_argument(name,nargs='+')
        else:
            choices={'split':['development'],'mode':['controlled'],'validity_policy':['drop']}.get(key)
            p.add_argument(name,type=float if key=='timeout' else int if type(default) is int else str,choices=choices)
    group=p.add_mutually_exclusive_group()
    group.add_argument('--dry-run',action='store_true')
    group.add_argument('--preflight-only',action='store_true')
    p.add_argument('--retry-failed',action='store_true')
    a=p.parse_args();path=a.output_dir/'config.json'
    old=json.loads(path.read_text()) if path.exists() else None
    if old and old.get('method')!=METHOD:p.error('Output belongs to another version; use a new directory')
    for key,default in DEFAULTS.items():
        if getattr(a,key) is None:setattr(a,key,old['settings'].get(key,default) if old else default)
    if a.split!='development' or a.mode!='controlled' or a.validity_policy!='drop':
        p.error('Candidate A development build does not permit validation/test or alternative clinical modes')
    for key in ('predictions','notes','manifest'):
        if not getattr(a,key):p.error(f'--{key} is required for a new experiment')
        setattr(a,key,str(Path(getattr(a,key)).resolve()))
    a.base_url=a.base_url.rstrip('/')
    if (not a.base_url.endswith('/v1') or min(a.limit,a.candidate_limit,a.max_failed_notes,a.max_attempts)<=0 or
        a.max_attempts>4 or
        a.timeout<=0 or a.minimum_server_context<=0 or
        not 1<=a.min_output_tokens<=a.initial_output_tokens<=a.max_output_tokens or
        not a.initial_output_tokens<=a.controller_output_tokens<=30000 or
        not a.min_output_tokens<=a.verifier_output_tokens<=30000 or a.max_output_tokens>30000):
        p.error('Invalid settings or unbounded token budget')
    if a.all_notes and a.aids:p.error('Use --all-notes or --aids, not both')
    return a


def make_config(settings,cases,cohort,reference,prompts):
    sources={}
    for folder in [ROOT,Path(clh_refinement.__file__).parent]:
        for p in folder.glob('*.py'):sources[folder.name+'/'+p.name]=p.read_text()
    parent=Path(gold_error_analysis.__file__).parent
    for name in ['data.py','icd2022.py','report.py','build_icd2022.py']:
        sources['gold_error_analysis/'+name]=(parent/name).read_text()
    return {'method':METHOD,'settings':settings,'cohort':cohort,'aids':list(cases),
        'input_hashes':{a:digest(c) for a,c in cases.items()},'code_hash':digest(sources),
        'prompt_hash':digest(prompts),'official_reference':reference.manifest,
        'generation':dict(temperature=0,top_p=1,seed=1,enable_thinking=False),
        'gold_in_runtime':False,'scope':'individual evaluated notes, then admission union',
        'policy':{'clinical_rounds':1,'retrieval':'V1 ranking and fixed candidate limit; formatting only',
                  'verifier_requests_per_note':1,'relocation':'same note, unique exact/whitespace quotation',
                  'commit':'atomic per issue; unsupported new codes preserve old codes',
                  'uncertainty_routing':'Clinical support and code-mapping/applicability uncertainty are separate; retrieval is not permission to edit',
                  'verifier_failure':'no unverified edits; baseline fallback explicitly incomplete'}}


def summarize(output,config,cases):
    result=base_summarize(output,config,cases)
    records=[load_record(p,digest(config),config['input_hashes'][p.stem]) for p in
             (output/'records').glob('*.json') if p.stem in cases]
    checks=[v for r in records for v in r.get('evidence_verification',{}).values()]
    result.update(method=config['method'],
                  completed_record_stage_coverage={
                      'audit':sum(r.get('audit') is not None for r in records),
                      'controller':sum(r.get('proposals') is not None for r in records),
                      'verifier':sum(bool(r.get('verifier_invoked')) for r in records)},
                  audit_clinical_support_counts=dict(Counter(i['clinical_support'] for r in records if r.get('audit') for i in r['audit']['issues'])),
                  audit_coding_uncertainty_counts=dict(Counter(i['coding_uncertainty'] for r in records if r.get('audit') for i in r['audit']['issues'])),
                  routing_reason_counts=dict(Counter(d['dispatch_reason'] for r in records for d in r.get('routing_decisions',{}).values())),
                  verification_results=dict(Counter('accepted' if v['accepted'] else 'deferred' for v in checks)),
                  relocated_edit_count=sum(v['relocated'] for v in checks),
                  verification_limitations='Semantic decisions are model judgments, not independent clinical adjudication')
    atomic_json(output/'summary.json',result)
    return result


def main():
    args=arguments();os.umask(0o077);output=args.output_dir.resolve()
    if output.exists() and not (output/'config.json').exists():
        # run.sh opens its console log through tee before the Python process starts.
        unexpected=[p for p in output.iterdir() if not (
            p.is_file() and not p.is_symlink() and p.name.startswith('console_') and p.suffix=='.log')]
        if unexpected:raise Failure('output_location','New output directory must be empty except launcher console logs')
    output.mkdir(parents=True,exist_ok=True)
    with (output/'.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        settings={k:getattr(args,k) for k in DEFAULTS}
        cases,cohort=prepare(settings)
        if any(c['split']!='development' or len(c['notes'])!=1 for c in cases.values()):
            raise Failure('split_guard','Only single-note development inputs are allowed')
        reference=OfficialRetriever()
        prompts={k:(ROOT/'prompts'/f'{k}.txt').read_text() for k in ('auditor','controller','verifier')}
        config=make_config(settings,cases,cohort,reference,prompts);path=output/'config.json'
        if path.exists() and json.loads(path.read_text())!=config:
            raise Failure('configuration_changed','Settings/source/prompts/inputs changed; use a new experiment')
        atomic_json(path,config);atomic_json(output/'runtime_cases.json',cases)
        atomic_json(output/'environment.json',{'python':platform.python_version(),'created_utc':now()})
        for folder in ('records','attempts','stages','sessions'):(output/folder).mkdir(exist_ok=True)
        for name,text in prompts.items():(output/f'{name}_prompt.txt').write_text(text)
        print(json.dumps({'method':METHOD,'cohort':cohort,'gold_in_runtime':False}),flush=True)
        if args.dry_run:
            atomic_json(output/'offline_validity_checks.json',{a:reference.checks(c['predicted_codes']) for a,c in cases.items()})
            summarize(output,config,cases);print('Offline preparation passed; no server requests.');return 0
        client=ModelClient(output,settings,digest(config));started=time.monotonic()
        session={'started_utc':now(),'mode':'preflight' if args.preflight_only else 'inference'}
        session_path=output/'sessions'/f'{uuid.uuid4().hex}.json';atomic_json(session_path,session)
        stopped=None
        try:
            if args.preflight_only:
                plans=[]
                for a,case in cases.items():
                    work=runtime_case(case,reference)
                    plans.append({'aid':a,**client.plan(audit_messages(work,reference,prompts['auditor']),args.initial_output_tokens)})
                atomic_json(output/'preflight_plan.json',{'audit':plans,
                    'dynamic_preflight':'Controller and verifier tokenized immediately before sending; no note truncation'})
            else:
                failed=0
                for a,case in cases.items():
                    record_path=output/'records'/f'{a}.json'
                    if record_path.exists():
                        prior=load_record(record_path,digest(config),digest(case))
                        if prior['status']=='ok' or not args.retry_failed:continue
                    try:result=refine(case,reference,client,prompts,settings)
                    except Failure as exc:
                        if exc.kind in {'invalid_checkpoint','ambiguous_request'}:raise
                        result={'status':'fallback_after_failure','error_kind':exc.kind,'error':str(exc),
                            'baseline_codes':case['predicted_codes'],
                            'validity_codes':runtime_case(case,reference)['predicted_codes'],
                            'final_codes':case['predicted_codes'],'audit':None,'tools':{},
                            'proposals':None,'evidence_verification':{},'changes':[]}
                        failed+=1
                        if exc.kind in {'transport_error','http_error','thinking_enabled','model_error',
                                        'context_configuration','verifier_attempt_exhausted'}:stopped=exc.kind
                        if failed>=args.max_failed_notes:stopped='failure_budget_reached'
                    row={**result,'aid':a,'config_hash':digest(config),'input_hash':digest(case)}
                    row['record_hash']=digest(row);atomic_json(record_path,row)
                    print(json.dumps({'aid':a,'status':row['status'],
                        'applied_changes':sum(c.get('applied',False) for c in row['changes'])}),flush=True)
                    if stopped:break
        except (Failure,httpx.HTTPError) as exc:
            stopped=exc.kind if isinstance(exc,Failure) else type(exc).__name__;session['error']=str(exc)
        finally:
            client.close();session.update(finished_utc=now(),elapsed_seconds=time.monotonic()-started,stopped=stopped)
            atomic_json(session_path,session);summary=summarize(output,config,cases)
        print(json.dumps(summary,indent=2));print('Candidate A results:',output)
        return int(bool(stopped or (not args.preflight_only and (
            summary['failed_or_incomplete'] or not summary['accounting_complete']))))


if __name__=='__main__':raise SystemExit(main())

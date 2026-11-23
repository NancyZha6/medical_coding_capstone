"""Recover only unsuccessful notes, then build a format-consistent evaluation view."""
import argparse
from copy import deepcopy
import fcntl
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import uuid

import httpx

from clh_refinement.client import ModelClient, now, usage_summary
from clh_refinement.data import Failure, atomic_json, digest
from clh_refinement.protocol import (audit_messages, controller_messages, routed_tools,
                                     validate_audit)
from clh_refinement.reference import OfficialRetriever
from clh_refinement.run import load_record, refine, runtime_case
from . import METHOD
from .core import build_view, deduplicate_audit, load_base, offline_audit

ROOT = Path(__file__).resolve().parent
CONCISE_AUDIT = (
    '\nTargeted technical recovery: keep the exact required schema and complete code coverage. '
    'Keep each coverage reason within 350 characters, each issue reason within 600 characters, '
    'the clinical concept within 180 characters, and the text-review summary within 800 characters. '
    'Use at most four distinct, most relevant source IDs per evidence_refs list. '
    'Do not repeat IDs, keys, diagnoses, or paragraphs. These are concise explanations, not a second clinical note. '
    'Review the complete unchanged note and preserve all original evidence and uncertainty requirements. '
)


class RecoveryClient(ModelClient):
    def __init__(self, output, settings, config_hash, cases, repairs, audit_tokens, client=None):
        super().__init__(output, settings, config_hash, client)
        self.cases, self.repairs, self.audit_tokens = cases, repairs, audit_tokens

    def call(self, aid, stage, make_messages, schema, validator):
        work = runtime_case(self.cases[aid], self.reference, self.settings['validity_policy'])
        if stage == 'audit' and aid in self.repairs:
            audit = deepcopy(self.repairs[aid]['audit'])
            # Revalidate through the exact original callback; never synthesize an API response.
            return validator(json.dumps(audit, ensure_ascii=False))
        if stage != 'audit':
            return super().call(aid, stage, make_messages, schema, validator)
        old = self.settings
        self.settings = {**old, 'initial_output_tokens': self.audit_tokens, 'max_output_tokens': self.audit_tokens}
        def repaired_validator(content):
            audit, patches = deduplicate_audit(content, work)
            result = validator(json.dumps(audit, ensure_ascii=False))
            atomic_json(self.output/'audit_normalizations'/f'{aid}_{digest(content)}.json', {
                'content_hash': digest(content), 'patches': patches,
                'policy': 'Only repeated evidence IDs removed; unchanged v1 validator passed'})
            return result
        try:
            return super().call(aid, stage, make_messages, schema, repaired_validator)
        finally:
            self.settings = old


def get_recovered(output, config, cases):
    result = {}
    for aid,case in cases.items():
        path = output/'records'/f'{aid}.json'
        if path.exists():
            result[aid] = load_record(path,digest(config),digest(case))
    return result


def resources(base, output, config, cases, original):
    recovered = get_recovered(output,config,cases)
    base_usage, new_usage = usage_summary(base), usage_summary(output)
    b = base_usage['recorded_api_tokens_all_attempts']
    n = new_usage['recorded_api_tokens_all_attempts']
    total = {k:b[k]+n[k] for k in b}
    base_summary = json.loads((base/'summary.json').read_text())
    sessions = [json.loads(p.read_text()) for p in (output/'sessions').glob('*.json')]
    new_seconds = sum(s.get('elapsed_seconds',0) for s in sessions if s['mode']=='inference')
    complete = sum(r['status']=='ok' for r in original.values()) + sum(r['status']=='ok' for r in recovered.values())
    result = {'method':METHOD, 'base_dir':str(base),'cohort':base_summary['cohort'],
        'recovery_notes':len(cases),'completed_recovery_notes':sum(r['status']=='ok' for r in recovered.values()),
        'combined_completed_notes':complete,'combined_failed_or_incomplete':len(original)-complete,
        'base_api_tokens_all_attempts':b,'recovery_api_tokens_all_attempts':n,
        'recorded_api_tokens_all_attempts':total,
        'base_sent_attempts':base_usage['sent_attempts'],'recovery_sent_attempts':new_usage['sent_attempts'],
        'sent_attempts_without_usage':base_usage['sent_attempts_without_usage']+new_usage['sent_attempts_without_usage'],
        'unfinished_requests':base_usage['unfinished_requests']+new_usage['unfinished_requests'],
        'accounting_complete':base_usage['accounting_complete'] and new_usage['accounting_complete'],
        'base_inference_session_seconds_sum':base_summary['inference_session_seconds_sum'],
        'recovery_inference_session_seconds_sum':new_seconds,
        'inference_session_seconds_sum':base_summary['inference_session_seconds_sum']+new_seconds,
        'unfinished_recovery_sessions':sum('finished_utc' not in s for s in sessions),
        'scope':'Frozen development run plus recorded new recovery attempts. Offline audit deduplication adds zero API tokens; pilot and earlier CLH/gold-analysis costs excluded.',
        'gold_in_model_requests':False}
    atomic_json(output/'summary.json',result)
    return result,recovered


def arguments():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--base-dir',type=Path)
    p.add_argument('--audit-output-tokens',type=int)
    p.add_argument('--base-url')
    modes=p.add_mutually_exclusive_group()
    modes.add_argument('--dry-run',action='store_true')
    modes.add_argument('--preflight-only',action='store_true')
    modes.add_argument('--report-only',action='store_true')
    p.add_argument('--evaluate',action='store_true',help='Only with report-only: evaluate the canonical combined view')
    p.add_argument('--view-name',default='combined_canonical')
    a=p.parse_args()
    existing=a.output_dir/'config.json'
    old=json.loads(existing.read_text()) if existing.exists() else None
    if old and old.get('method')!=METHOD:
        p.error('Output directory belongs to another experiment')
    if a.base_dir is None:
        if not old:p.error('--base-dir is required for a new recovery')
        a.base_dir=Path(old['base_dir'])
    a.base_dir=a.base_dir.resolve()
    if a.audit_output_tokens is None:a.audit_output_tokens=old['audit_output_tokens'] if old else 30000
    if a.base_url is None and old:a.base_url=old['settings']['base_url']
    if not 2048<=a.audit_output_tokens<=30000:p.error('Audit output budget must be between 2048 and 30000')
    if not re.fullmatch(r'[A-Za-z0-9_-]+',a.view_name):p.error('Use a plain view folder name')
    if a.evaluate and not a.report_only:p.error('--evaluate requires --report-only')
    return a


def main():
    args=arguments()
    os.umask(0o077)
    output=args.output_dir.resolve()
    if output==args.base_dir or args.base_dir in output.parents:
        raise Failure('output_location','Keep recovery output separate from the frozen base directory')
    output.mkdir(parents=True,exist_ok=True)
    with (output/'.lock').open('a') as lock,(args.base_dir/'.lock').open('r') as source_lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        fcntl.flock(source_lock,fcntl.LOCK_SH|fcntl.LOCK_NB)
        reference=OfficialRetriever()
        base_config,all_cases,original,base_prompts,fingerprints,failed=load_base(args.base_dir,reference)
        if not failed:raise Failure('nothing_to_recover','All frozen base notes already succeeded')
        if not usage_summary(args.base_dir)['accounting_complete']:
            raise Failure('ambiguous_request','Base has unconfirmed requests or missing usage; inspect before recovery')
        cases={a:all_cases[a] for a in failed}
        settings={**base_config['settings'],'all_notes':False,'aids':failed}
        if args.base_url:settings['base_url']=args.base_url.rstrip('/')
        if not settings['base_url'].endswith('/v1'):raise Failure('configuration','Expected a /v1 API URL')
        prompts={**base_prompts,'auditor':base_prompts['auditor']+CONCISE_AUDIT}
        repairs={}
        for aid,case in cases.items():
            repaired=offline_audit(args.base_dir,aid,runtime_case(case,reference,settings['validity_policy']))
            if repaired:repairs[aid]=repaired
        config={'method':METHOD,'base_dir':str(args.base_dir),'base_fingerprints':fingerprints,
            'settings':settings,'aids':list(cases),'input_hashes':{a:digest(c) for a,c in cases.items()},
            'audit_output_tokens':args.audit_output_tokens,'prompt_hash':digest(prompts),
            'code_hash':digest({p.name:p.read_text() for p in ROOT.glob('*.py')}),
            'offline_repairs_hash':digest(repairs),'gold_in_model_requests':False,
            'policy':'Reuse only validated evidence-ID deduplication; rerun unresolved stages; retain all original clinical content and original v1 edit validator.'}
        path=output/'config.json'
        if path.exists() and json.loads(path.read_text())!=config:
            raise Failure('configuration_changed','Frozen source, recovery code, prompts or settings changed; use a new directory')
        atomic_json(path,config)
        for name in ('attempts','stages','records','sessions','offline_audits','audit_normalizations'):
            (output/name).mkdir(exist_ok=True)
        atomic_json(output/'runtime_cases.json',cases)
        for aid,repair in repairs.items():atomic_json(output/'offline_audits'/f'{aid}.json',repair)
        for name,text in prompts.items():(output/f'{name}_prompt.txt').write_text(text)
        print(json.dumps({'recovery_notes':list(cases),'audits_reused_after_duplicate_only_repair':list(repairs),
                          'original_successful_notes_preserved':sum(r['status']=='ok' for r in original.values()),
                          'audit_output_budget':args.audit_output_tokens,'thinking':False}),flush=True)
        if args.dry_run:
            summary,_=resources(args.base_dir,output,config,cases,original)
            print('Offline recovery preparation passed; no model requests sent.')
            return 0
        if args.report_only:
            summary,recovered=resources(args.base_dir,output,config,cases,original)
            view=build_view(output/args.view_name,base_config,all_cases,original,recovered,summary,reference)
            print('Canonical combined view:',view)
            if args.evaluate:
                if not (view/'evaluation/evaluation.json').exists():
                    subprocess.run([sys.executable,'-m','clh_refinement.evaluate','--run-dir',str(view),
                        '--predictions',str(view/'evaluation_inputs/canonical_baseline_predictions.json'),
                        '--manifest',base_config['settings']['manifest'],'--clh-project-root',str(ROOT.parent),
                        '--output-dir',str(view/'evaluation')],check=True)
                report=json.loads((view/'evaluation/evaluation.json').read_text())
                if report['runtime_config_hash']!=digest(json.loads((view/'config.json').read_text())):
                    raise Failure('evaluation_mismatch','Existing evaluation belongs to a different view')
                print('unit variant exact_micro exact_macro exact_precision exact_recall | original_CLH_micro')
                for row in report['results']:
                    print(row['unit'],row['variant'],*[f'{row[k]:.6f}' for k in ('f1_micro','f1_macro','precision','recall')],
                          '|',f"{row['original_clh_monitor']['f1_micro']:.6f}")
                    if row['variant']=='refined':print('Paired changes:',row['paired_changes_from_baseline'])
                differences=[{'unit':row['unit'],'variant':row['variant'],'metric':key,
                              'exact':row[key],'original_clh':row['original_clh_monitor'][key]}
                             for row in report['results'] for key in ('f1_micro','f1_macro','precision','recall')
                             if not math.isclose(row[key],row['original_clh_monitor'][key],rel_tol=1e-5,abs_tol=1e-6)]
                atomic_json(view/'metric_alignment.json',{'four_metrics_match_original_clh':not differences,
                            'differences':differences,'policy':'Formatting only; no predictions silently deleted.'})
                if differences:print('Remaining metric-universe differences:',json.dumps(differences))
            print(json.dumps(summary,indent=2))
            return int(bool(summary['combined_failed_or_incomplete']))
        client=RecoveryClient(output,settings,digest(config),cases,repairs,args.audit_output_tokens)
        client.reference=reference
        session_id=uuid.uuid4().hex
        session={'mode':'preflight' if args.preflight_only else 'inference','started_utc':now()}
        session_path=output/'sessions'/f'{session_id}.json'
        started=time.monotonic()
        atomic_json(session_path,session)
        stopped=None
        try:
            saved=get_recovered(output,config,cases)
            plans=[]
            for aid,case in cases.items():
                if saved.get(aid,{}).get('status')=='ok':continue
                work=runtime_case(case,reference,settings['validity_policy'])
                if args.preflight_only:
                    if aid in repairs:
                        audit=repairs[aid]['audit']
                        tools=routed_tools(work,audit,reference,settings['candidate_limit'])
                        active=any(t['route']!='retain_or_defer' for t in tools.values())
                        if audit['issues'] and active:
                            messages=controller_messages(work,audit,tools,prompts['controller'])
                            plans.append({'aid':aid,'stage':'controller',**client.plan(messages,settings['initial_output_tokens'])})
                    else:
                        messages=audit_messages(work,reference,prompts['auditor'])
                        # plan() must be allowed to reserve the larger audit budget.
                        old=client.settings
                        client.settings={**old,'max_output_tokens':args.audit_output_tokens}
                        try:plans.append({'aid':aid,'stage':'audit',**client.plan(messages,args.audit_output_tokens)})
                        finally:client.settings=old
                    continue
                try:
                    result=refine(case,reference,client,prompts,settings)
                except Failure as exc:
                    result={'status':'fallback_after_failure','error_kind':exc.kind,'error':str(exc),
                        'baseline_codes':case['predicted_codes'],'validity_codes':reference.valid_only(case['predicted_codes']),
                        'final_codes':case['predicted_codes'],'audit':None,'tools':{},'changes':[]}
                    if exc.kind in {'transport_error','http_error','thinking_enabled','model_error','context_configuration','invalid_checkpoint','ambiguous_request'}:
                        stopped=exc.kind
                row={**result,'aid':aid,'config_hash':digest(config),'input_hash':digest(case),
                     'audit_source':'offline_duplicate_reference_repair' if aid in repairs else 'new_targeted_audit',
                     'base_record_hash':original[aid]['record_hash']}
                row['record_hash']=digest(row)
                atomic_json(output/'records'/f'{aid}.json',row)
                print(json.dumps({'aid':aid,'status':row['status'],'error_kind':row.get('error_kind')}),flush=True)
                if stopped:break
            if args.preflight_only:atomic_json(output/'preflight_plan.json',plans)
        except (Failure,httpx.HTTPError) as exc:
            stopped=exc.kind if isinstance(exc,Failure) else type(exc).__name__
            session['error']=str(exc)
        finally:
            client.close()
            session.update(finished_utc=now(),elapsed_seconds=time.monotonic()-started,stopped=stopped)
            atomic_json(session_path,session)
            summary,_=resources(args.base_dir,output,config,cases,original)
        print(json.dumps(summary,indent=2))
        print('Recovery folder:',output)
        return int(bool(stopped or (not args.preflight_only and summary['combined_failed_or_incomplete'])))


if __name__=='__main__':
    raise SystemExit(main())

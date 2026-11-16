"""Recover only incomplete admissions without editing a frozen v2.1 run."""
import argparse
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import re
from types import SimpleNamespace
import time
import uuid

import httpx

from gold_error_analysis import run as original
from gold_error_analysis.data import Failure, atomic_json, digest
from gold_error_analysis.report import choice_content, validate_records
from .core import convert_fixed, fixed_schema, offline_candidate
from .report import export

ROOT = Path(__file__).parent
METHOD = 'gold_fixed_assignment_recovery_v1'


def now():
    return datetime.now(timezone.utc).isoformat()


def load_base(base):
    frozen = json.loads((base/'config.json').read_text())
    if frozen.get('method') != 'gold_informed_known_difference_classification_v2_1_icd2022':
        raise Failure('base_version', 'This recovery requires an unchanged gold-informed v2.1 run')
    config, cases, cohort, system, user = original.configuration(SimpleNamespace(**frozen['settings']))
    if config != frozen:
        raise Failure('base_changed', 'Base code, inputs, prompts or settings changed; restore the frozen version before recovery')
    valid, invalid = validate_records(base, frozen, cases)
    if invalid:
        raise Failure('base_invalid', 'Base saved records failed replay; inspect before recovery')
    attempts = [json.loads(p.read_text()) for p in (base/'attempts').glob('*.json')]
    return frozen, cases, cohort, system, user, valid, attempts


def messages(case, system, user, appendix, feedback=''):
    result = original.messages(case, system, user)
    if '\nOUTPUT\n' not in system:
        raise Failure('base_version', 'Could not locate the frozen original output-protocol section')
    result[0]['content'] = system.split('\nOUTPUT\n',1)[0] + '\n\n' + appendix
    if feedback:
        result[1]['content'] += '\nRecovery validation feedback: ' + feedback
    return result


def checked_attempt_id(value):
    if not isinstance(value,str) or re.fullmatch('[0-9a-f]{32}', value) is None:
        raise Failure('record_error', 'Invalid attempt identifier')
    return value


def replay(output, base, config, cases, targets):
    valid, invalid = {}, {}
    for path in (output/'records').glob('*.json'):
        try:
            record = json.loads(path.read_text())
            aid, meta = path.stem, record['metadata']
            if aid not in targets or meta['admission_id'] != aid or meta['recovery_config_hash'] != digest(config):
                raise Failure('record_error','Record scope or fingerprint mismatch')
            if meta['input_hash'] != digest(cases[aid]):
                raise Failure('record_error','Case changed')
            attempt_id = checked_attempt_id(meta['attempt_id'])
            folder = base/'attempts' if meta['source']=='offline_structural_repair' else output/'attempts'
            attempt = json.loads((folder/f'{attempt_id}.json').read_text())
            if attempt['admission_id'] != aid or attempt['input_hash'] != digest(cases[aid]):
                raise Failure('record_error','Attempt provenance mismatch')
            if meta['source']=='offline_structural_repair':
                if attempt['config_hash'] != config['base_config_hash'] or digest(attempt) != meta['source_attempt_digest']:
                    raise Failure('record_error','Source attempt changed')
                analysis, wire, repairs = offline_candidate(attempt, cases[aid])
            elif meta['source']=='fixed_assignment_recovery':
                if (attempt['status']!='ok' or attempt['recovery_config_hash']!=digest(config)
                        or attempt['schema_hash']!=digest(fixed_schema(cases[aid]))):
                    raise Failure('record_error','Recovery attempt changed')
                analysis, wire, _ = convert_fixed(choice_content(attempt['raw_response']), cases[aid])
                repairs = []
                if attempt.get('usage') != attempt['raw_response'].get('usage'):
                    raise Failure('record_error','Usage differs from raw API response')
            else:
                raise Failure('record_error','Unknown recovery source')
            if analysis!=record['analysis'] or wire!=record['canonical_wire'] or repairs!=record['structural_repairs']:
                raise Failure('record_error','Recovered result differs from original full-validator replay')
            valid[aid] = record
        except (Failure,ValueError,KeyError,TypeError,AttributeError,OSError):
            invalid[path.stem] = 'Recovery record failed raw-response/source/full-validator replay'
    return valid, invalid


def metadata(aid, case, config, source, attempt):
    return {'admission_id': aid, 'subject_id': case['subject_id'], 'split':'development',
            'source':source,'attempt_id':attempt['attempt_id'],'input_hash':digest(case),
            'recovery_config_hash':digest(config)}


def offline_recover(output, config, cases, targets, attempts, valid):
    audit = {}
    for aid in targets:
        if aid in valid:
            continue
        failures = []
        candidates = sorted([a for a in attempts if a['admission_id']==aid], key=lambda a:a.get('started_utc',''), reverse=True)
        for attempt in candidates:
            try:
                if attempt['config_hash']!=config['base_config_hash'] or attempt['input_hash']!=digest(cases[aid]):
                    raise Failure('attempt_changed','Source attempt fingerprint mismatch')
                analysis, wire, repairs = offline_candidate(attempt,cases[aid])
            except (Failure,ValueError,KeyError,TypeError,AttributeError) as exc:
                failures.append({'attempt_id':attempt.get('attempt_id'), 'status':getattr(exc,'kind',type(exc).__name__),
                                 'message':str(exc) if isinstance(exc,Failure) else 'Source attempt is not replayable'})
                continue
            meta = metadata(aid,cases[aid],config,'offline_structural_repair',attempt)
            meta['source_attempt_digest'] = digest(attempt)
            record = {'metadata':meta,'analysis':analysis,'canonical_wire':wire,'structural_repairs':repairs}
            atomic_json(output/'records'/f'{aid}.json',record)
            valid[aid] = record
            print(f'admission={aid} recovered=offline original_validator=passed changed_flags={len(repairs)} new_api_tokens=0',flush=True)
            break
        audit[aid] = {'offline_recovered':aid in valid,'candidate_failures':failures}
    atomic_json(output/'offline_repair_audit.json',audit)


def infer(output, config, cases, pending, system, user, appendix, preflight_only, session_id):
    settings = config['settings']
    with httpx.Client(timeout=httpx.Timeout(settings['timeout'],connect=10)) as client:
        response = client.get(settings['base_url']+'/models',timeout=15)
        response.raise_for_status()
        card = next((c for c in response.json()['data'] if c['id']==settings['model']),None)
        if card is None or card.get('root')!=settings['expected_model_root']:
            raise Failure('model_error','Server does not advertise the frozen checkpoint')
        context = card.get('max_model_len')
        if not isinstance(context,int) or context<settings['minimum_server_context']:
            raise Failure('context_configuration','Server context is below the frozen minimum')
        plans, over = [], []
        for aid in pending:
            count = original.tokenize(client,settings,messages(cases[aid],system,user,appendix))
            row = {'admission_id':aid,'prompt_tokens':count,'available_output':context-count-64}
            try:
                row['initial_output_budget'] = original.budget(count,context,settings['initial_output_tokens'],settings)
            except Failure:
                over.append(aid)
            plans.append(row)
        atomic_json(output/'preflight_plan.json',{'requests':plans,'needs_larger_context':over,'server_context':context})
        print(json.dumps({'pending_admissions':pending,'needs_larger_context':over}),flush=True)
        if over:
            raise Failure('context_overflow','Recovery input does not fit; no new model requests sent')
        if preflight_only:
            return
        for aid in pending:
            case, feedback, desired = cases[aid], '', settings['initial_output_tokens']
            request_schema = fixed_schema(case)
            for index in range(settings['max_attempts']):
                attempt = {'attempt_id':uuid.uuid4().hex,'admission_id':aid,'input_hash':digest(case),
                    'recovery_config_hash':digest(config),'schema_hash':digest(request_schema),'started_utc':now(),
                    'inference_sent':False,'usage':None,'status':'preparing','retry_index':index,
                    'session_id':session_id,'feedback':feedback}
                path = output/'attempts'/f"{attempt['attempt_id']}.json"
                started, retry, halt = time.monotonic(), True, False
                try:
                    prompt = messages(case,system,user,appendix,feedback)
                    count = original.tokenize(client,settings,prompt)
                    limit = original.budget(count,context,desired,settings)
                    attempt.update(prompt_tokens_preflight=count,max_tokens=limit,messages_hash=digest(prompt))
                    payload = {'model':settings['model'],'messages':prompt,'temperature':0,'top_p':1,'seed':1,
                        'max_tokens':limit,'stream':False,'chat_template_kwargs':{'enable_thinking':False},
                        'structured_outputs':{'json':request_schema}}
                    attempt.update(status='in_flight',inference_sent=True)
                    atomic_json(path,attempt)
                    response = client.post(settings['base_url']+'/chat/completions',json=payload)
                    attempt.update(http_status=response.status_code,raw_http_response=response.text)
                    response.raise_for_status()
                    raw = response.json()
                    attempt.update(raw_response=raw,usage=raw.get('usage'))
                    choices = raw.get('choices') or []
                    attempt['finish_reason'] = choices[0].get('finish_reason') if choices else None
                    if attempt['finish_reason']=='length':
                        retry = limit<min(settings['max_output_tokens'],context-count-64)
                        desired = min(settings['max_output_tokens'],max(limit+1,limit*2))
                    analysis, wire, _ = convert_fixed(choice_content(raw),case)
                    attempt['status'] = 'ok'
                except Failure as exc:
                    attempt.update(status=exc.kind,error={'message':str(exc)})
                    feedback = str(exc)
                    if exc.kind in {'context_overflow','thinking_enabled'}:
                        halt = True
                except httpx.HTTPStatusError as exc:
                    retry = exc.response.status_code in {429,502,503,504}
                    halt = not retry
                    feedback = 'http_error'
                    attempt.update(status='http_error',error={'http_status':exc.response.status_code})
                except (httpx.ConnectError,httpx.ConnectTimeout):
                    feedback = 'connection_error'
                    attempt.update(status='connection_error',error={'message':'Connection failed'})
                except httpx.HTTPError as exc:
                    halt = True
                    attempt.update(status='transport_error',error={'type':type(exc).__name__})
                except (ValueError,KeyError,TypeError,AttributeError):
                    feedback = 'response_schema'
                    attempt.update(status='response_schema',error={'message':'Response shape was not usable'})
                attempt.update(finished_utc=now(),elapsed_seconds=time.monotonic()-started)
                atomic_json(path,attempt)
                if attempt['status']=='ok':
                    atomic_json(output/'records'/f'{aid}.json',{'metadata':metadata(aid,case,config,'fixed_assignment_recovery',attempt),
                        'analysis':analysis,'canonical_wire':wire,'structural_repairs':[]})
                    print(f'admission={aid} recovered=fixed_assignment original_validator=passed',flush=True)
                    break
                print(f'admission={aid} status={attempt["status"]} attempt={index+1}/{settings["max_attempts"]}',flush=True)
                if halt:
                    raise Failure(attempt['status'],'Stopped after a context, transport, server or thinking error; inspect before retrying')
                if not retry:
                    break
                if index+1<settings['max_attempts']:
                    time.sleep(min(2**index,5))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base-run',type=Path)
    parser.add_argument('--output-dir',type=Path,required=True)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--offline-only',action='store_true')
    modes.add_argument('--preflight-only',action='store_true')
    modes.add_argument('--report-only',action='store_true')
    parser.add_argument('--retry-failed',action='store_true')
    args = parser.parse_args()
    os.umask(0o077)
    output = args.output_dir.resolve()
    existing_path = output/'recovery_config.json'
    existing = json.loads(existing_path.read_text()) if existing_path.exists() else None
    base = args.base_run.resolve() if args.base_run else Path(existing['base_run']) if existing else None
    if base is None or base==output or base in output.parents or output in base.parents:
        parser.error('Provide --base-run for a new recovery and use a separate output directory')
    output.mkdir(parents=True,exist_ok=True,mode=0o700)
    with (base/'.lock').open('r') as base_lock, (output/'.lock').open('a') as lock:
        fcntl.flock(base_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        frozen,cases,cohort,system,user,originals,base_attempts = load_base(base)
        targets = [a for a in cases if a not in originals]
        appendix = (ROOT/'system_appendix.txt').read_text()
        config = {'method':METHOD,'base_run':str(base),'base_config_hash':digest(frozen),
            'settings':frozen['settings'],'targets':targets,'base_valid_admissions':list(originals),
            'code_hash':digest({p.name:p.read_text() for p in ROOT.glob('*.py')}),'appendix_hash':digest(appendix)}
        if existing and existing!=config:
            raise Failure('recovery_changed','Recovery code, base records or configuration changed; use a new directory')
        for name in ('records','attempts','sessions'):
            (output/name).mkdir(exist_ok=True)
        if not existing:
            atomic_json(existing_path,config)
            (output/'recovery_system_appendix.txt').write_text(appendix)
        valid,invalid = replay(output,base,config,cases,targets)
        if invalid and not args.report_only:
            raise Failure('invalid_checkpoint','Recovery records failed replay; inspect rather than overwrite')
        failure = None
        session = None
        try:
            if not args.report_only:
                sid,started = uuid.uuid4().hex,time.monotonic()
                session = {'session_id':sid,'started_utc':now(),
                    'mode':'offline' if args.offline_only else 'preflight' if args.preflight_only else 'inference'}
                atomic_json(output/'sessions'/f'{sid}.json',session)
                offline_recover(output,config,cases,targets,base_attempts,valid)
                prior = {json.loads(p.read_text())['admission_id'] for p in (output/'attempts').glob('*.json')}
                pending = [a for a in targets if a not in valid and (args.retry_failed or a not in prior)]
                if pending and not args.offline_only:
                    infer(output,config,cases,pending,system,user,appendix,args.preflight_only,sid)
        except (Failure,httpx.HTTPError,ValueError) as exc:
            failure = getattr(exc,'kind',type(exc).__name__)
        finally:
            if session is not None:
                session.update(finished_utc=now(),elapsed_seconds=time.monotonic()-started)
                atomic_json(output/'sessions'/f'{sid}.json',session)
            recovered,invalid = replay(output,base,config,cases,targets)
            summary = export(output,base,config,cases,cohort,originals,recovered,invalid,base_attempts)
        print(json.dumps({k:summary[k] for k in ('completed_admissions','recovered_admissions','failed_or_incomplete',
            'missing_admission_ids','recovery_source_counts','recovery_tokens_all_attempts','tokens_all_recorded_attempts')},indent=2))
        print(f'Combined results folder: {output}')
        if failure:
            print(f'Stopped: {failure}; inspect recovery attempts/preflight')
            return 1
        return 0 if args.offline_only or args.preflight_only else int(bool(summary['failed_or_incomplete'] or invalid))


if __name__=='__main__':
    raise SystemExit(main())

"""CLI for an independent gold-informed, admission-level development experiment."""
import argparse
from datetime import datetime, timezone
import fcntl
import importlib.metadata
import hashlib
import json
from pathlib import Path
import os
import platform
import time
import uuid

import httpx

from .data import Failure, atomic_json, catalogue, digest, prepare
from .protocol import deterministic_analysis, schema, validate_content
from .icd2022 import DEFAULT_REFERENCE_DIR, enrich_cases, load_reference
from .report import choice_content, csv_rows, summarize, validate_records

ROOT = Path(__file__).resolve().parent
METHOD = 'gold_informed_known_difference_classification_v2_1_icd2022'
DEFAULTS = {'predictions': None, 'notes': None, 'manifest': None,
            'base_url': 'http://127.0.0.1:6546/v1', 'model': 'qwen38-27b',
            'expected_model_root': '/netapp3/raw_data3/share/llm_public_host/Qwen3.8-27B',
            'expected_baseline_notes': 560, 'expected_admissions': 183,
            'expected_development_notes': 355, 'all_development': False,
            'limit': 2, 'admission_ids': None, 'initial_output_tokens': 8192,
            'max_output_tokens': 30000, 'min_output_tokens': 2048, 'max_attempts': 3,
            'timeout': 1800.0, 'minimum_server_context': 65536,
            'reference_dir': str(DEFAULT_REFERENCE_DIR), 'baseline_icd_xml': None}


def now():
    return datetime.now(timezone.utc).isoformat()


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    for key, default in DEFAULTS.items():
        name = '--' + key.replace('_', '-')
        if key == 'all_development':
            parser.add_argument(name, action='store_true', default=None)
        elif key == 'admission_ids':
            parser.add_argument(name, nargs='+')
        else:
            kind = float if key == 'timeout' else int if isinstance(default, int) else str
            parser.add_argument(name, type=kind)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--dry-run', action='store_true', help='Offline inputs/differences only')
    modes.add_argument('--preflight-only', action='store_true', help='Server model/token checks, no generation')
    modes.add_argument('--report-only', action='store_true', help='Offline replay and statistics')
    parser.add_argument('--retry-failed', action='store_true')
    args = parser.parse_args()
    path = args.output_dir / 'config.json'
    existing = json.loads(path.read_text()) if path.exists() else None
    if existing and existing.get('method') != METHOD:
        parser.error('Output directory belongs to another experiment')
    saved = existing['settings'] if existing else {}
    for key, default in DEFAULTS.items():
        if getattr(args, key) is None:
            setattr(args, key, saved.get(key, default))
    for key in ('predictions', 'notes', 'manifest'):
        if getattr(args, key) is None:
            parser.error(f'--{key} is required for a new run')
        setattr(args, key, str(Path(getattr(args, key)).resolve()))
    args.base_url = args.base_url.rstrip('/')
    if (not args.base_url.endswith('/v1') or args.limit < 1 or args.max_attempts < 1
            or args.timeout <= 0 or args.minimum_server_context < 1
            or not 1 <= args.min_output_tokens <= args.initial_output_tokens <= args.max_output_tokens):
        parser.error('Invalid URL, counts, timeout or token budgets')
    if args.admission_ids and args.all_development:
        parser.error('Choose explicit admissions or --all-development')
    return args


def configuration(args):
    settings = {key: getattr(args, key) for key in DEFAULTS}
    cases, cohort = prepare(settings)
    bank, reference_manifest = load_reference(settings['reference_dir'])
    if settings['baseline_icd_xml']:
        baseline_sha = hashlib.sha256(Path(settings['baseline_icd_xml']).read_bytes()).hexdigest()
        if baseline_sha != reference_manifest['sources']['tabular.xml']['sha256']:
            raise Failure('reference_version', 'Baseline XML differs from the pinned FY2022 April tabular snapshot')
    enrich_cases(cases, bank)
    system = (ROOT / 'prompts/system.txt').read_text()
    user = (ROOT / 'prompts/user.txt').read_text()
    config = {'method': METHOD, 'settings': settings,
              'admission_ids': list(cases), 'cohort': cohort, 'official_reference': reference_manifest,
              'input_hashes': {a: digest(c) for a, c in cases.items()},
              'prompt_hash': digest({'system': system, 'user': user}),
              'code_hash': digest({p.name: p.read_text() for p in ROOT.glob('*.py')}),
              'scope': 'development evaluated notes only',
              'generation': {'temperature': 0, 'top_p': 1, 'seed': 1, 'enable_thinking': False}}
    return config, cases, cohort, system, user


def model_reference(case):
    """Send all reference content, with provenance kept in the local audit only."""
    context = case.get('reference_context', {})
    return {'release': context.get('release'), 'limits': context.get('limits'),
        'code_columns': ['original_code', 'normalized_code', 'status', 'description'],
        'code_checks': [[r[k] for k in ('original_code', 'normalized_code', 'status', 'description')]
                        for r in context.get('code_checks', [])],
        'rule_columns': ['kind', 'owner', 'text'],
        'rules': {rid: [r[k] for k in ('kind', 'owner', 'text')]
                  for rid, r in context.get('rules', {}).items()},
        'index_matches': {c: {'shown': r['shown'], 'total_matches': r['total_matches']}
                          for c, r in context.get('index_matches', {}).items()}}


def compact_json(value):
    return json.dumps(value, ensure_ascii=False, separators=(',', ':'))


def messages(case, system, template, feedback=''):
    _, text = catalogue(case)
    automatic = [{k: issue[k] for k in ('difference_ids', 'error_type', 'reason', 'difference_items', 'rule_refs')}
                 for issue in case.get('automatic_issues', [])]
    user = template.format(
        admission_id=case['admission_id'], clinical_notes=text,
        clh_report=compact_json({'predicted_codes': case['predicted_codes'],
                               'predictions_by_note': case['predictions_by_note'],
                               'ordering': 'unordered'}),
        ground_truth=compact_json({'reference_codes': case['gold_codes'],
                                  'scope': 'same evaluated notes; unordered'}),
        differences=compact_json(case.get('model_differences', case['differences'])),
        automatic_checks=compact_json(automatic),
        official_reference=compact_json(model_reference(case)),
        feedback=('Prior response failed validation: ' + feedback + '. Recheck complete unique difference coverage and source IDs; do not invent explanations.') if feedback else '')
    return [{'role': 'system', 'content': system}, {'role': 'user', 'content': user}]


def budget(count, context, desired, settings):
    available = context - count - 64
    if available < settings['min_output_tokens']:
        raise Failure('context_overflow', 'Complete input leaves insufficient output reserve; no source text was truncated')
    return min(desired, settings['max_output_tokens'], available)


def tokenize(client, settings, message):
    response = client.post(settings['base_url'].removesuffix('/v1') + '/tokenize', json={
        'model': settings['model'], 'messages': message, 'add_generation_prompt': True,
        'chat_template_kwargs': {'enable_thinking': False}}, timeout=60)
    response.raise_for_status()
    count = response.json().get('count')
    if not isinstance(count, int) or isinstance(count, bool) or count < 1:
        raise Failure('tokenization_error', 'No usable token count returned')
    return count


def metadata(config, case, source, **extra):
    return {'admission_id': case['admission_id'], 'config_hash': digest(config),
            'subject_id': case['subject_id'], 'split': 'development',
            'evaluated_note_ids': [n['note_id'] for n in case['notes']],
            'input_hash': digest(case), 'source': source, **extra}


def infer(args, output, config, cases, system, user):
    settings = config['settings']
    valid, invalid = validate_records(output, config, cases)
    if invalid:
        raise Failure('invalid_checkpoint', 'Saved records failed replay; inspect before resuming')
    prior = {json.loads(p.read_text())['admission_id'] for p in (output / 'attempts').glob('*.json')}
    pending = {a: c for a, c in cases.items() if a not in valid and (args.retry_failed or a not in prior)}
    if not args.preflight_only:
        for a, case in list(pending.items()):
            if not case.get('model_differences', case['differences']):
                source = 'deterministic_reference_checks' if case['differences'] else 'deterministic_exact_match'
                atomic_json(output / 'records' / f'{a}.json', {
                    'metadata': metadata(config, case, source),
                    'analysis': deterministic_analysis(case)})
                valid[a] = True
                pending.pop(a)
                print(f'admission={a} status={source} model_called=false', flush=True)
    pending = {a: c for a, c in pending.items() if c.get('model_differences', c['differences'])}
    if not pending:
        return
    session_id, started = uuid.uuid4().hex, time.monotonic()
    session = {'session_id': session_id, 'mode': 'preflight' if args.preflight_only else 'inference', 'started_utc': now()}
    session_path = output / 'sessions' / f'{session_id}.json'
    atomic_json(session_path, session)
    try:
        with httpx.Client(timeout=httpx.Timeout(settings['timeout'], connect=10)) as client:
            response = client.get(settings['base_url'] + '/models', timeout=15)
            response.raise_for_status()
            card = next((c for c in response.json()['data'] if c['id'] == settings['model']), None)
            if card is None or card.get('root') != settings['expected_model_root']:
                raise Failure('model_error', 'Server does not advertise the configured checkpoint')
            context = card.get('max_model_len')
            if not isinstance(context, int) or context < settings['minimum_server_context']:
                raise Failure('context_configuration', 'Server context is below the configured minimum')
            session['model_card'] = card
            plans, over = [], []
            for a, case in pending.items():
                prompt = messages(case, system, user)
                count = tokenize(client, settings, prompt)
                row = {'admission_id': a, 'prompt_tokens': count, 'available_output': context - count - 64,
                       'prompt_characters': sum(len(m['content']) for m in prompt),
                       'source_note_characters': sum(len(n['text']) for n in case['notes']),
                       'minimum_output_tokens': settings['min_output_tokens'],
                       'required_total_tokens_minimum': count + settings['min_output_tokens'] + 64}
                try:
                    row['initial_output_budget'] = budget(count, context, settings['initial_output_tokens'], settings)
                except Failure:
                    over.append(a)
                plans.append(row)
            atomic_json(output / 'preflight_plan.json', {'pending_model_requests': len(pending),
                        'actual_server_context': context, 'needs_larger_context': over, 'requests': plans})
            print(json.dumps({'pending_model_requests': len(pending), 'actual_server_context': context, 'needs_larger_context': over}), flush=True)
            if args.preflight_only:
                return
            if over:
                raise Failure('context_overflow', 'Preflight failed; no model requests sent')
            def metrics(phase):
                try:
                    response = client.get(settings['base_url'].removesuffix('/v1') + '/metrics', timeout=10)
                    response.raise_for_status()
                    (output / 'sessions' / f'{session_id}_{phase}.prom').write_text(response.text)
                except httpx.HTTPError:
                    session[f'{phase}_metrics_available'] = False
            metrics('before')
            try:
                for a, case in pending.items():
                    refs, _ = catalogue(case)
                    atomic_json(output / 'catalogues' / f'{a}.json', refs)
                    request_schema = schema(case)
                    desired, feedback = settings['initial_output_tokens'], ''
                    for index in range(settings['max_attempts']):
                        attempt = {'attempt_id': uuid.uuid4().hex, 'session_id': session_id, 'admission_id': a,
                                   'config_hash': digest(config), 'input_hash': digest(case),
                                   'schema_hash': digest(request_schema), 'started_utc': now(),
                                   'retry_index': index, 'usage': None, 'inference_sent': False,
                                   'actual_server_context': context, 'feedback_kind': feedback}
                        path = output / 'attempts' / f"{attempt['attempt_id']}.json"
                        timer, retryable, stop_run = time.monotonic(), True, False
                        try:
                            prompt = messages(case, system, user, feedback)
                            count = tokenize(client, settings, prompt)
                            limit = budget(count, context, desired, settings)
                            attempt.update(prompt_tokens_preflight=count, max_tokens=limit, messages_hash=digest(prompt))
                            payload = {'model': settings['model'], 'messages': prompt, 'temperature': 0,
                                       'top_p': 1, 'seed': 1, 'max_tokens': limit, 'stream': False,
                                       'chat_template_kwargs': {'enable_thinking': False},
                                       'structured_outputs': {'json': request_schema}}
                            attempt.update(inference_sent=True, status='in_flight', elapsed_seconds=0)
                            atomic_json(path, attempt)
                            response = client.post(settings['base_url'] + '/chat/completions', json=payload)
                            attempt.update(http_status=response.status_code, raw_http_response=response.text)
                            response.raise_for_status()
                            raw = response.json()
                            attempt.update(raw_response=raw, usage=raw.get('usage'))
                            if raw.get('choices') and isinstance(raw['choices'], list):
                                attempt['finish_reason'] = raw['choices'][0].get('finish_reason')
                            if attempt.get('finish_reason') == 'length':
                                retryable = limit < min(settings['max_output_tokens'], context - count - 64)
                                desired = min(settings['max_output_tokens'], max(limit + 1, limit * 2))
                            analysis, wire = validate_content(choice_content(raw), case)
                            attempt['status'] = 'ok'
                        except Failure as exc:
                            attempt.update(status=exc.kind, error={'kind': exc.kind, 'message': str(exc)})
                            feedback = str(exc)
                            if exc.kind in {'context_overflow', 'thinking_enabled'}:
                                retryable = False
                            if exc.kind == 'thinking_enabled':
                                stop_run = True
                        except httpx.HTTPStatusError as exc:
                            attempt.update(status='http_error', error={'http_status': exc.response.status_code})
                            retryable = exc.response.status_code in {429, 502, 503, 504}
                            stop_run = not retryable
                            feedback = 'http_error'
                        except (httpx.ConnectError, httpx.ConnectTimeout):
                            attempt.update(status='connection_error', error={'kind': 'connection_error'})
                        except httpx.HTTPError as exc:
                            retryable = False
                            stop_run = True
                            attempt.update(status='transport_error', error={'type': type(exc).__name__})
                        except (ValueError, TypeError, KeyError, AttributeError):
                            attempt.update(status='response_schema', error={'kind': 'response_schema'})
                            feedback = 'response_schema'
                        attempt.update(finished_utc=now(), elapsed_seconds=time.monotonic() - timer)
                        atomic_json(path, attempt)
                        if attempt['status'] == 'ok':
                            atomic_json(output / 'records' / f'{a}.json', {
                                'metadata': metadata(config, case, 'llm_gold_informed',
                                                     attempt_id=attempt['attempt_id'], usage=attempt['usage']),
                                'analysis': analysis, 'wire_analysis': wire})
                            valid[a] = True
                            print(f'admission={a} status=ok completed={len(valid)}/{len(cases)} classification={analysis["classification_status"]}', flush=True)
                            break
                        print(f'admission={a} status={attempt["status"]} attempt={index+1}/{settings["max_attempts"]}', flush=True)
                        if stop_run:
                            raise Failure(attempt['status'], 'Run stopped after a transport, server or thinking-mode error; inspect before retrying')
                        if not retryable:
                            break
                        if index + 1 < settings['max_attempts']:
                            time.sleep(min(2 ** index, 10))
            finally:
                metrics('after')
    finally:
        session.update(finished_utc=now(), elapsed_seconds=time.monotonic() - started)
        atomic_json(session_path, session)


def main():
    args = arguments()
    os.umask(0o077)
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True, mode=0o700)
    with (output / '.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        config, cases, cohort, system, user = configuration(args)
        path = output / 'config.json'
        if path.exists() and json.loads(path.read_text()) != config:
            raise Failure('configuration_changed', 'Inputs, selection, prompts or code changed; use a new directory')
        if not path.exists():
            atomic_json(path, config)
            (output / 'system_prompt.txt').write_text(system)
            (output / 'user_template.txt').write_text(user)
            versions = {}
            for package in ('pydantic', 'httpx', 'pyarrow', 'polars'):
                try:
                    versions[package] = importlib.metadata.version(package)
                except importlib.metadata.PackageNotFoundError:
                    versions[package] = None
            atomic_json(output / 'environment.json', {'python': platform.python_version(), 'packages': versions, 'created_utc': now()})
        for name in ('attempts', 'records', 'sessions', 'catalogues'):
            (output / name).mkdir(exist_ok=True)
        atomic_json(output / 'official_reference_manifest.json', config['official_reference'])
        atomic_json(output / 'automatic_reference_checks.json', {
            a: {'automatic_issues': c.get('automatic_issues', []),
                'remaining_model_difference_ids': [d['difference_id'] for d in c['model_differences']],
                'code_checks': c['reference_context']['code_checks']} for a, c in cases.items()})
        atomic_json(output / 'input_membership.json', {a: [n['note_id'] for n in c['notes']] for a, c in cases.items()})
        identifiers = [{'aid': f"{a}_{n['note_id']}", 'note_id': n['note_id'], 'hadm_id': a,
                        'subject_id': c['subject_id'], 'split': 'development'}
                       for a, c in cases.items() for n in c['notes']]
        csv_rows(output / 'evaluated_identifier_manifest.csv', identifiers,
                 ['aid', 'note_id', 'hadm_id', 'subject_id', 'split'])
        rows = [{'admission_id': a, **d} for a, c in cases.items() for d in c['differences']]
        csv_rows(output / 'baseline_differences.csv', rows, ['admission_id', 'difference_id', 'kind', 'code'])
        print(json.dumps({'cohort': cohort, 'selected_admissions': len(cases),
                          'selected_model_cases': sum(bool(c['model_differences']) for c in cases.values()),
                          'automatic_check_groups': sum(len(c['automatic_issues']) for c in cases.values()),
                          'selected_NA_controls': sum(not c['differences'] for c in cases.values()),
                          'gold_in_model_input': True, 'thinking': False}), flush=True)
        failure = None
        try:
            if not (args.dry_run or args.report_only):
                infer(args, output, config, cases, system, user)
        except (Failure, httpx.HTTPError, ValueError) as exc:
            failure = exc.kind if isinstance(exc, Failure) else type(exc).__name__
        finally:
            summary = summarize(output, config, cases, cohort)
        print(json.dumps({k: summary[k] for k in ('completed_admissions', 'model_analyzed_admissions', 'deterministic_NA_admissions', 'failed_or_incomplete', 'unclassified_difference_items', 'tokens_this_experiment_all_attempts')}, indent=2))
        print(f'Results folder: {output}')
        if failure:
            print(f'Stopped: {failure}; inspect saved preflight/attempt records')
            return 1
        if args.dry_run:
            return 0
        if args.preflight_only:
            plan = output / 'preflight_plan.json'
            return int(plan.exists() and bool(json.loads(plan.read_text())['needs_larger_context']))
        return int(bool(summary['failed_or_incomplete'] or summary['invalid_records']))


if __name__ == '__main__':
    raise SystemExit(main())

"""Run a one-round, note-level Evidence Auditor and Adaptive Controller."""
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

from . import METHOD
from .client import ModelClient, now, usage_summary
from .data import Failure, atomic_json, digest, prepare
from .protocol import (apply_correction, audit_messages, audit_schema, controller_messages,
                       correction_schema, routed_tools, validate_audit)
from .reference import OfficialRetriever

ROOT = Path(__file__).resolve().parent
DEFAULTS = {'predictions': None, 'notes': None, 'manifest': None, 'split': 'development',
            'mode': 'controlled', 'validity_policy': 'drop', 'limit': 2, 'all_notes': False, 'aids': None,
            'expected_baseline_notes': 560, 'base_url': 'http://127.0.0.1:6546/v1', 'model': 'qwen38-27b',
            'expected_model_root': '/netapp3/raw_data3/share/llm_public_host/Qwen3.8-27B',
            'minimum_server_context': 65536, 'initial_output_tokens': 4096, 'max_output_tokens': 16384,
            'min_output_tokens': 2048, 'max_attempts': 3, 'timeout': 1800.0, 'candidate_limit': 8,
            'max_failed_notes': 3}


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output-dir', type=Path, required=True)
    for key, default in DEFAULTS.items():
        name = '--' + key.replace('_', '-')
        if key == 'all_notes':
            p.add_argument(name, action='store_true', default=None)
        elif key == 'aids':
            p.add_argument(name, nargs='+')
        else:
            choices = {'split': ['development', 'validation', 'test'],
                       'mode': ['baseline', 'validity', 'audit', 'controlled'],
                       'validity_policy': ['drop', 'report']}.get(key)
            kind = float if key == 'timeout' else int if type(default) is int else str
            p.add_argument(name, type=kind, choices=choices)
    modes = p.add_mutually_exclusive_group()
    modes.add_argument('--dry-run', action='store_true', help='Offline membership and validity checks only')
    modes.add_argument('--preflight-only', action='store_true', help='Tokenize audit requests; no generation')
    p.add_argument('--retry-failed', action='store_true', help='Retry unresolved notes, reusing valid saved stages')
    args = p.parse_args()
    old = args.output_dir / 'config.json'
    saved = json.loads(old.read_text()) if old.exists() else None
    if saved and saved.get('method') != METHOD:
        p.error('Output directory belongs to another experiment')
    for key, default in DEFAULTS.items():
        if getattr(args, key) is None:
            setattr(args, key, saved['settings'].get(key, default) if saved else default)
    for key in ('predictions', 'notes', 'manifest'):
        if not getattr(args, key):
            p.error(f'--{key} is required for a new run')
        setattr(args, key, str(Path(getattr(args, key)).resolve()))
    args.base_url = args.base_url.rstrip('/')
    if not (args.base_url.endswith('/v1') and args.limit > 0 and args.max_attempts > 0
            and args.timeout > 0 and args.candidate_limit > 0 and args.minimum_server_context > 0 and args.max_failed_notes > 0
            and 1 <= args.min_output_tokens <= args.initial_output_tokens <= args.max_output_tokens):
        p.error('Invalid counts, URL, timeout or token budgets')
    if args.all_notes and args.aids:
        p.error('Select --all-notes or --aids, not both')
    return args


def make_config(settings, cases, cohort, reference, prompts):
    from gold_error_analysis import data, icd2022, report
    code = {p.name: p.read_text() for p in ROOT.glob('*.py')}
    for m in (data, icd2022, report):
        p = Path(m.__file__)
        code['dependency/' + p.name] = p.read_text()
    return {'method': METHOD, 'settings': settings, 'cohort': cohort, 'aids': list(cases),
            'input_hashes': {aid: digest(c) for aid, c in cases.items()},
            'code_hash': digest(code), 'prompt_hash': digest(prompts),
            'official_reference': reference.manifest,
            'generation': {'temperature': 0, 'top_p': 1, 'seed': 1, 'enable_thinking': False},
            'gold_in_runtime': False, 'scope': 'individual evaluated notes, then admission union', 'round_limit': 1}


def runtime_case(case, reference, policy):
    return {**case, 'predicted_codes': reference.valid_only(case['predicted_codes'])
            if policy == 'drop' else case['predicted_codes']}


def refine(case, reference, client, prompts, settings):
    baseline = case['predicted_codes']
    validity = reference.valid_only(baseline)
    mode = settings['mode']
    work = runtime_case(case, reference, settings['validity_policy'])
    if mode in {'baseline', 'validity'}:
        return {'status': 'ok', 'baseline_codes': baseline, 'validity_codes': validity,
                'final_codes': baseline if mode == 'baseline' else validity,
                'audit': None, 'tools': {}, 'changes': []}
    audit = client.call(case['aid'], 'audit',
        lambda feedback: audit_messages(work, reference, prompts['auditor'], feedback),
        audit_schema(work), lambda content: validate_audit(content, work))
    result = {'status': 'ok', 'baseline_codes': baseline, 'validity_codes': validity,
              'final_codes': baseline, 'audit': audit, 'tools': {}, 'changes': []}
    if mode == 'audit':
        return result  # True audit-only ablation does not change even invalid baseline codes.
    result['final_codes'] = work['predicted_codes']
    if settings['validity_policy'] == 'drop':
        result['changes'] = [{'issue_type': 'E07', 'action': 'delete', 'old_codes': [code], 'new_codes': [],
                              'applied': True, 'reason': 'Nonassignable under pinned FY2022 complete-code rule',
                              'verification': 'automated_code_validity_check',
                              'code_check': reference.checks([code])[0]} for code in baseline if code not in validity]
    if not audit['issues']:
        return result
    tools = routed_tools(work, audit, reference, settings['candidate_limit'])
    result['tools'] = tools
    if all(t['route'] == 'retain_or_defer' for t in tools.values()):
        result['changes'] += [{'issue_id': i['issue_id'], 'issue_type': i['issue_type'],
                               'action': 'defer', 'applied': False, 'reason': i['reason']} for i in audit['issues']]
        return result
    final, trace = client.call(case['aid'], 'controller',
        lambda feedback: controller_messages(work, audit, tools, prompts['controller'], feedback),
        correction_schema(audit, work, tools), lambda content: apply_correction(content, work, audit, tools, reference))
    result['final_codes'] = final
    result['changes'] += trace
    return result


def load_record(path, config_hash, input_hash):
    row = json.loads(path.read_text())
    checksum = row.pop('record_hash')
    if checksum != digest(row) or row['config_hash'] != config_hash or row['input_hash'] != input_hash:
        raise Failure('invalid_checkpoint', 'Record checksum or fingerprint changed')
    row['record_hash'] = checksum
    return row


def summarize(output, config, cases):
    records = {}
    for aid in cases:
        path = output / 'records' / f'{aid}.json'
        if path.exists():
            records[aid] = load_record(path, digest(config), config['input_hashes'][aid])
    ok = sum(r['status'] == 'ok' for r in records.values())
    predictions = []
    for aid, case in cases.items():
        row = records.get(aid)
        predictions.append({k: case[k] for k in ('aid', 'note_id', 'hadm_id', 'subject_id', 'split')})
        predictions[-1].update(output=row['final_codes'] if row else case['predicted_codes'],
                               status=row['status'] if row else 'not_run',
                               fallback_to_baseline=row is None or row['status'] != 'ok')
    atomic_json(output / 'predictions.json', predictions)
    sessions = [json.loads(p.read_text()) for p in (output / 'sessions').glob('*.json')]
    summary = {'method': METHOD, 'mode': config['settings']['mode'],
               'validity_policy': config['settings']['validity_policy'], 'cohort': config['cohort'], 'gold_in_runtime': False,
               'completed_notes': ok, 'failed_or_incomplete': len(cases)-ok,
               'status_counts': dict(Counter(r['status'] for r in records.values())),
               'applied_changes': sum(c.get('applied', False) for r in records.values() for c in r.get('changes', [])),
               'rejected_edit_proposals': sum(bool(c.get('rejection_reason')) for r in records.values() for c in r.get('changes', [])),
               'audit_issue_counts': dict(Counter(i['issue_type'] for r in records.values() if r.get('audit') for i in r['audit']['issues'])),
               'inference_session_seconds_sum': sum(s.get('elapsed_seconds', 0) for s in sessions if s['mode'] == 'inference'),
               'unfinished_sessions': sum('finished_utc' not in s for s in sessions), **usage_summary(output),
               'fallback_policy': 'Unresolved notes retain baseline for full-cohort evaluation and remain explicitly incomplete.'}
    atomic_json(output / 'summary.json', summary)
    return summary


def main():
    args = arguments()
    os.umask(0o077)
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    with (output / '.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        settings = {k: getattr(args, k) for k in DEFAULTS}
        cases, cohort = prepare(settings)
        reference = OfficialRetriever()
        prompts = {name: (ROOT / 'prompts' / f'{name}.txt').read_text() for name in ('auditor', 'controller')}
        config = make_config(settings, cases, cohort, reference, prompts)
        path = output / 'config.json'
        if path.exists() and json.loads(path.read_text()) != config:
            raise Failure('configuration_changed', 'Runtime inputs/code/prompts changed; use a new output directory')
        atomic_json(path, config)
        atomic_json(output / 'runtime_cases.json', cases)
        atomic_json(output / 'environment.json', {'python': platform.python_version(), 'created_utc': now()})
        for name in ('records', 'attempts', 'stages', 'sessions'):
            (output / name).mkdir(exist_ok=True)
        for name, text in prompts.items():
            (output / f'{name}_prompt.txt').write_text(text)
        print(json.dumps({'cohort': cohort, 'gold_in_runtime': False, 'mode': args.mode}), flush=True)
        if args.dry_run:
            atomic_json(output / 'offline_validity_checks.json', {aid: reference.checks(c['predicted_codes']) for aid, c in cases.items()})
            summarize(output, config, cases)
            print('Offline preparation complete; no server/model requests sent.')
            return 0
        client = ModelClient(output, settings, digest(config))
        session_id, started = uuid.uuid4().hex, time.monotonic()
        session = {'started_utc': now(), 'mode': 'preflight' if args.preflight_only else 'inference'}
        session_path = output / 'sessions' / f'{session_id}.json'
        atomic_json(session_path, session)
        stopped = None
        try:
            if args.preflight_only:
                plans = []
                for aid, case in cases.items():
                    if args.mode not in {'baseline', 'validity'}:
                        work = runtime_case(case, reference, args.validity_policy)
                        messages = audit_messages(work, reference, prompts['auditor'])
                        plans.append({'aid': aid, **client.plan(messages, args.initial_output_tokens)})
                atomic_json(output / 'preflight_plan.json', {'auditor_requests': plans,
                    'controller_preflight': 'Dynamic, immediately before each correction call; controller input depends on its audit.'})
            else:
                failures = 0
                for aid, case in cases.items():
                    record_path = output / 'records' / f'{aid}.json'
                    if record_path.exists():
                        prior = load_record(record_path, digest(config), digest(case))
                        if prior['status'] == 'ok' or not args.retry_failed:
                            continue
                    try:
                        result = refine(case, reference, client, prompts, settings)
                    except Failure as exc:
                        if exc.kind in {'invalid_checkpoint', 'ambiguous_request'}:
                            raise
                        result = {'status': 'fallback_after_failure', 'error_kind': exc.kind, 'error': str(exc),
                                  'baseline_codes': case['predicted_codes'], 'validity_codes': reference.valid_only(case['predicted_codes']),
                                  'final_codes': case['predicted_codes'], 'audit': None, 'tools': {}, 'changes': []}
                        failures += 1
                        if exc.kind in {'transport_error', 'http_error', 'thinking_enabled', 'model_error', 'context_configuration'}:
                            stopped = exc.kind
                        if failures >= args.max_failed_notes:
                            stopped = 'failure_budget_reached'
                    row = {**result, 'aid': aid, 'config_hash': digest(config), 'input_hash': digest(case)}
                    row['record_hash'] = digest(row)
                    atomic_json(record_path, row)
                    print(json.dumps({'aid': aid, 'status': row['status'], 'applied_changes': sum(c.get('applied', False) for c in row['changes'])}), flush=True)
                    if stopped:
                        break
        except (Failure, httpx.HTTPError) as exc:
            stopped = exc.kind if isinstance(exc, Failure) else type(exc).__name__
            session['error'] = str(exc)
        finally:
            client.close()
            session.update(finished_utc=now(), elapsed_seconds=time.monotonic()-started, stopped=stopped)
            atomic_json(session_path, session)
            summary = summarize(output, config, cases)
        print(json.dumps(summary, indent=2))
        print(f'Results folder: {output}')
        return int(bool(stopped or (not args.preflight_only and summary['failed_or_incomplete'])))


if __name__ == '__main__':
    raise SystemExit(main())

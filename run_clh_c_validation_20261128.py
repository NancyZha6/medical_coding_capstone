"""Frozen C08/C24/COV8 validation comparison; no test or service management."""
import argparse
from contextlib import ExitStack
from copy import deepcopy
import fcntl
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time
import uuid

from clh_refinement.data import Failure, atomic_json, digest
from clh_refinement.client import now, usage_summary
from clh_refinement.run import load_record
from clh_c_full_20261128_v3 import run as frozen
from clh_c_full_20261128_v3 import pipeline as p
from clh_c_full_20261128_v3.execution import execute as original_execute
from clh_c_full_20261128_v3 import evaluate as ev
from clh_b_compact_20261127.study import load_study
from recover_clh_c_full_20261128 import Adapter, GuardedClient, sha
from clh_c_full_20261128_v3.recovery import recover_note

ARMS = frozen.ARMS
PROJECT = Path(__file__).resolve().parent
SCRIPT = Path(__file__).resolve()
DEFAULT_SOURCE = Path('/scratch/yz705/clh_b_compact_workflow_UhYeGdbM/validation')
POLICY = ('Original frozen requests and prompts. On exhausted complete triage coverage/claim-state '
          'responses, conservatively defer contradictions and remove ineligible priorities. On '
          'exhausted addition evidence errors, replay valid stages and split missing batches into '
          'single concepts with source-ID constraints. No added priorities or gold-driven recovery.')


def check_cases(cases):
    allowed = {'aid', 'note_id', 'hadm_id', 'subject_id', 'split', 'notes', 'predicted_codes'}
    if (len(cases), len({c['hadm_id'] for c in cases.values()}),
        len({c['subject_id'] for c in cases.values()})) != (121, 59, 59):
        raise Failure('scope', 'Expected complete validation: 121 notes / 59 admissions / 59 patients')
    if any(c['split'] != 'validation' or set(c) != allowed or c['aid'] != a for a, c in cases.items()):
        raise Failure('scope', 'Validation runtime fields only; no gold or test inputs')


def prepare(args):
    source = args.source.resolve()
    old, cases, _, old_prompts = load_study(source)
    check_cases(cases)
    development = args.development_recovery.resolve()
    recovery_cfg = frozen.read(development / 'config.json')
    summary = frozen.read(development / 'summary.json')
    if summary['recovered_notes'] != 8 or summary['failed_or_incomplete'] or not summary['accounting_complete']:
        raise Failure('development_gate', 'Complete accounted development recovery required')
    full = Path(recovery_cfg['full'])
    prompts = frozen.read(full / 'prompts.json')
    if prompts['controller'] != old_prompts['controller']:
        raise Failure('prompt_changed', 'Validation B1 Controller prompt differs from development')
    upstream = {}
    fingerprints = {}
    def capture(path): fingerprints[str(path)] = sha(path)
    for name in ('config.json', 'runtime_cases.json', 'audit_cache.json', 'shared_audit_cost.json',
                 'audit_provenance.json', 'controller_prompt.txt', 'b1/config.json'):
        capture(source / name)
    bc = frozen.read(source / 'b1/config.json')
    if not usage_summary(source / 'b1')['accounting_complete']:
        raise Failure('accounting', 'Unconfirmed source B1 usage')
    for aid, case in cases.items():
        path = source / 'b1/records' / (aid + '.json')
        upstream[aid] = load_record(path, digest(bc), digest(case))
        if upstream[aid]['status'] != 'ok': raise Failure('upstream', 'All B1 source notes must be successful')
        capture(path)
    root = args.study_dir.resolve()
    if root.exists() and any(root.iterdir()): raise Failure('output', 'Use a fresh study directory')
    configs = {}
    for arm, url in zip(ARMS, (args.c08_url, args.c24_url, args.cov8_url)):
        dev_cfg, _, _, dev_prompts = frozen.load(full, arm)
        if dev_prompts != prompts: raise Failure('prompt_changed', 'Development arm prompts differ')
        if old['official_reference'] != dev_cfg['identity']['reference']:
            raise Failure('reference_changed', 'Validation and development must use the same pinned FY2022 reference')
        if not url.startswith('http://127.0.0.1:') or not url.endswith('/v1'):
            raise Failure('endpoint', 'Explicit loopback API ending in /v1 required')
        identity = deepcopy(dev_cfg['identity'])
        identity['settings']['base_url'] = url
        configs[arm] = {'method': 'clh_c_validation_20261128', 'identity': identity,
            'case_hash': digest(cases), 'upstream_hash': digest(upstream), 'prompt_hash': digest(prompts),
            'source_study': str(source), 'source_fingerprints': fingerprints,
            'script_sha256': sha(SCRIPT), 'recovery_sha256': sha(PROJECT / 'recover_clh_c_full_20261128.py'),
            'development_recovery': str(development), 'development_recovery_config_hash': digest(recovery_cfg),
            'gold_in_runtime': False, 'policy': POLICY}
    if len({c['identity']['settings']['base_url'] for c in configs.values()}) != 3:
        raise Failure('endpoint', 'Three distinct APIs required')
    root.mkdir(parents=True, exist_ok=True)
    for name, data in (('runtime_cases.json', cases), ('upstream_B1.json', upstream), ('prompts.json', prompts)):
        atomic_json(root / name, data)
    for arm, config in configs.items():
        for folder in ('records', 'attempts', 'stages', 'sessions'):
            (root / arm / folder).mkdir(parents=True, exist_ok=True)
        atomic_json(root / arm / 'config.json', config)
    print(json.dumps({'study': str(root), 'notes': 121, 'admissions': 59, 'patients': 59,
                      'arms': ARMS, 'new_inference_requests': 0, 'policy': POLICY}, indent=2))


def load(root, arm):
    cfg = frozen.read(root / arm / 'config.json')
    cases = frozen.read(root / 'runtime_cases.json')
    upstream = frozen.read(root / 'upstream_B1.json')
    prompts = frozen.read(root / 'prompts.json')
    check_cases(cases)
    if (cfg['method'] != 'clh_c_validation_20261128' or cfg['identity']['arm'] != arm
        or cfg['identity']['sources'] != frozen.sources() or cfg['script_sha256'] != sha(SCRIPT)
        or cfg['recovery_sha256'] != sha(PROJECT / 'recover_clh_c_full_20261128.py')
        or cfg['case_hash'] != digest(cases) or cfg['upstream_hash'] != digest(upstream)
        or cfg['prompt_hash'] != digest(prompts)):
        raise Failure('source_changed', 'Pinned validation source or prepared inputs changed')
    for path, expected in cfg['source_fingerprints'].items():
        if sha(Path(path)) != expected: raise Failure('source_changed', 'Frozen validation B1 source changed')
    return cfg, cases, upstream, prompts


def execute(arm, case, upstream, reference, client, prompts, config):
    try:
        return original_execute(arm, case, upstream, reference, client, prompts, config)
    except Failure as exc:
        if arm != 'COV8' or exc.kind != 'attempts_exhausted': raise
        attempts = [frozen.read(f) for f in (client.output / 'attempts').glob(case['aid'] + '_*.json')]
        eligible = any(a.get('stage') == 'triage' and a.get('status') in {'coverage_error', 'claim_state'}
                       or a.get('stage', '').startswith('addition_') and a.get('status') == 'evidence_error'
                       for a in attempts)
        if not eligible: raise
        provenance = []
        adapter = Adapter(client, GuardedClient(client), config, case, provenance, upstream)
        row = recover_note(case, upstream, adapter, reference, prompts)
        row.update(conservative_recovery_used=True, recovery_provenance=provenance)
        return row


def status(root, arm):
    cfg, cases, _, _ = load(root, arm)
    folder = root / arm
    records = [load_record(folder / 'records' / (a + '.json'), digest(cfg), digest(c))
               for a, c in cases.items() if (folder / 'records' / (a + '.json')).exists()]
    sessions = [frozen.read(f) for f in (folder / 'sessions').glob('*.json')]
    result = {'arm': arm, 'notes': len(cases), 'successful_notes': sum(r['status'] == 'ok' for r in records),
              'failed_notes': sum(r['status'] != 'ok' for r in records), 'not_run': len(cases) - len(records),
              'conservatively_recovered_notes': sum(r.get('conservative_recovery_used', False) for r in records),
              'worker_session_seconds': sum(s.get('wall_seconds', 0) for s in sessions if s['mode'] == 'inference'),
              'unfinished_sessions': sum('finished_utc' not in s for s in sessions), **usage_summary(folder)}
    atomic_json(folder / 'summary.json', result)
    return result


def worker(root, arm, preflight=False):
    folder = root / arm
    with (folder / '.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        cfg, cases, upstream, prompts = load(root, arm)
        client = frozen.Client(folder, cfg['identity']['settings'], digest(cfg))
        reference = frozen.Retriever()
        session = {'started_utc': now(), 'mode': 'preflight' if preflight else 'inference'}
        session_path = folder / 'sessions' / (uuid.uuid4().hex + '.json')
        atomic_json(session_path, session)
        start = time.monotonic(); stopped = None; plans = []; consecutive = 0
        try:
            client.connect()
            for aid, case in cases.items():
                target = folder / 'records' / (aid + '.json')
                if target.exists():
                    record = load_record(target, digest(cfg), digest(case))
                    if record['status'] == 'ok': continue
                    raise Failure('inspect_failure', 'Saved failure requires inspection, not blind retry')
                if preflight:
                    if arm == 'COV8':
                        plan = client.plan(p.discovery_messages(case, prompts['discovery']), client.settings['initial_output_tokens'])
                    else:
                        work = {**case, 'predicted_codes': reference.valid_only(case['predicted_codes'])}
                        _, depth, plan = p.budgeted_retrieval(work, upstream[aid]['audit'], reference, client,
                            prompts['controller'], 8 if arm == 'C08' else 24, adaptive=arm == 'C24')
                        plan['candidate_limit'] = depth
                    plans.append({'aid': aid, **plan}); continue
                try: record = execute(arm, case, upstream[aid], reference, client, prompts, cfg)
                except Failure as exc:
                    record = {'status': 'fallback_after_failure', 'error_kind': exc.kind, 'error': str(exc),
                              'final_codes': upstream[aid]['final_codes'], 'changes': [], 'fallback_to_B1': True}
                    consecutive += 1
                    if exc.kind in frozen.FATAL or consecutive >= 2: stopped = exc.kind
                else: consecutive = 0
                frozen.save(folder, cfg, case, record)
                print(json.dumps({'aid': aid, 'status': record['status'], 'error_kind': record.get('error_kind'),
                    'applied_changes': sum(c.get('applied', False) for c in record.get('changes', []))}), flush=True)
                if stopped: break
        except (Exception, KeyboardInterrupt) as exc:
            stopped = getattr(exc, 'kind', type(exc).__name__); session['error'] = str(exc)
            print(json.dumps({'stopped': stopped, 'error': str(exc)}), flush=True)
        finally:
            client.close(); session.update(finished_utc=now(), wall_seconds=time.monotonic()-start, stopped=stopped)
            atomic_json(session_path, session)
        if preflight:
            atomic_json(folder / 'preflight.json', {'config_hash': digest(cfg), 'plans': plans, 'stopped': stopped,
                                                  'new_inference_requests': 0})
            print(json.dumps({'arm': arm, 'checked_notes': len(plans), 'stopped': stopped}), flush=True)
            return int(stopped is not None)
        result = status(root, arm); print(json.dumps(result, indent=2), flush=True)
        return int(stopped is not None or result['failed_notes'] or result['not_run'] or not result['accounting_complete'])


def launch(root, session):
    existing = subprocess.check_output(['tmux', 'list-windows', '-t', session, '-F', '#{window_name}'], text=True).splitlines()
    jobs = []
    endpoints = set()
    for arm in ARMS:
        cfg, cases, _, _ = load(root, arm)
        endpoints.add(cfg['identity']['settings']['base_url'])
        report = frozen.read(root / arm / 'preflight.json')
        if report['stopped'] or report['config_hash'] != digest(cfg) or {r['aid'] for r in report['plans']} != set(cases):
            raise Failure('preflight', 'Complete current preflight required for all arms')
        name = 'c_val_' + arm.lower() + '_' + digest(str(root))[:6]
        if name in existing or (root / arm / 'console.log').exists(): raise Failure('duplicate', 'Inspect existing validation queue')
        if any((root / arm / 'records').glob('*.json')): raise Failure('duplicate', 'Do not relaunch a started validation study')
        jobs.append((arm, name))
    if len(endpoints) != 3: raise Failure('endpoint', 'Concurrent arms require three distinct APIs')
    for arm, name in jobs:
        command = shlex.join([sys.executable, '-u', str(SCRIPT), 'worker', '--study-dir', str(root), '--arm', arm])
        command = 'cd ' + shlex.quote(str(PROJECT)) + ' && ' + command
        command += ' > ' + shlex.quote(str(root / arm / 'console.log')) + ' 2>&1'
        window = subprocess.check_output(['tmux', 'new-window', '-d', '-P', '-F', '#{window_id}', '-t', session, '-n', name], text=True).strip()
        subprocess.run(['tmux', 'send-keys', '-t', window, '-l', command], check=True)
        subprocess.run(['tmux', 'send-keys', '-t', window, 'Enter'], check=True)
        print('Started:', name, 'log:', root / arm / 'console.log', flush=True)


def evaluate(root, output):
    from clh_refinement_v2a_r1.reference import canonical_codes
    if output.exists(): raise Failure('output', 'Use a fresh evaluation directory')
    with ExitStack() as stack:
        configs = {}; all_records = {}; reports = {}
        for arm in ARMS:
            lock = stack.enter_context((root / arm / '.lock').open('a'))
            fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
            cfg, cases, upstream, _ = load(root, arm); configs[arm] = cfg
            reports[arm] = status(root, arm)
            if reports[arm]['not_run'] or reports[arm]['unfinished_sessions'] or not reports[arm]['accounting_complete']:
                raise Failure('incomplete', 'All arms must finish with complete usage before evaluation')
            all_records[arm] = {a: load_record(root / arm / 'records' / (a + '.json'), digest(cfg), digest(c)) for a,c in cases.items()}
        source = Path(cfg['source_study'])
        original_report = frozen.read(source / 'evaluation/evaluation.json')
        gold_path = source / 'evaluation/canonical_inputs_private.json'
        raw = frozen.read(gold_path)
        if original_report['split'] != 'validation' or not original_report['complete_inference'] or len(raw) != 121:
            raise Failure('scope', 'Requires the frozen complete validation comparison')
        lookup = {r['aid']:r for r in raw}
        if set(lookup) != set(cases): raise Failure('scope', 'Validation membership differs')
        reference = frozen.Retriever(); canon = lambda codes: canonical_codes(codes, reference.bank)
        rows = []
        for aid, case in cases.items():
            old = lookup[aid]
            if any(old[k] != case[k] for k in ('note_id','hadm_id','subject_id','split')) or canon(upstream[aid]['final_codes']) != old['b1']:
                raise Failure('scope', 'Identifier or frozen B1 mismatch')
            row = {k:case[k] for k in ('aid','note_id','hadm_id','subject_id','split')}
            row.update(gold=old['gold'], V1=old['v1'], B1=old['b1'])
            for arm in ARMS:
                record = all_records[arm][aid]; row[arm] = canon(record['final_codes'])
                if record['status'] != 'ok' and row[arm] != old['b1']: raise Failure('fallback', 'Failed notes must retain B1')
            if not set(row['B1']) <= set(row['COV8']): raise Failure('add_only', 'COV8 removed B1 codes')
            rows.append(row)
        fields = ['V1','B1',*ARMS]; admissions = ev.group(rows, fields); results = []
        for unit, sample in [('note', rows), ('admission', admissions)]:
            for field in fields:
                results.append({'unit':unit,'variant':field,**ev.metrics(sample, field),
                    'paired_changes_vs_B1':ev.changes([{**r,'baseline':r['B1']} for r in sample], field)})
        source_cfg = frozen.read(source / 'config.json'); aids = set(cases)
        shared = ev.ledger([Path(d) for d in source_cfg['audit_ledgers']], aids, {'audit'})
        b1 = ev.ledger([source / 'b1'], aids); costs = {}
        reference_tokens = {k:shared['recorded_total_tokens'][k]+b1['recorded_total_tokens'][k] for k in ev.TOKEN_KEYS}
        for arm in ARMS:
            own = ev.ledger([root / arm], aids)
            reuse = aids if arm == 'COV8' else {a for a,r in all_records[arm].items() if r['status'] != 'ok'}
            historical = ev.ledger([source / 'b1'], reuse)
            costs[arm] = {'new_validation_inference':own,
                'attributable_refinement_tokens':{k:shared['recorded_total_tokens'][k]+historical['recorded_total_tokens'][k]+own['recorded_total_tokens'][k] for k in ev.TOKEN_KEYS},
                'worker_session_seconds':reports[arm]['worker_session_seconds'],
                'accounting_complete':own['accounting_complete'] and shared['accounting_complete'] and historical['accounting_complete'],
                'scope':'Shared Auditor and required historical B1 decisions counted once per variant; baseline CLH excluded. Do not sum attributable totals as study expenditure.'}
        complete = all(not r['failed_notes'] for r in reports.values())
        report = {'split':'validation','notes':121,'admissions':59,'patients':59,
            'complete_inference':complete,'status':reports,'results':results,'costs':costs,
            'B1_reference_refinement_tokens':reference_tokens,'bootstrap':ev.paired_bootstrap(admissions,10000),
            'bootstrap_context':'Exploratory validation paired patient bootstrap; repeated validation use limits confirmatory interpretation.',
            'gold_source_sha256':sha(gold_path),'policy':POLICY,'test_accessed':False,
            'failure_policy':'All 121 notes retained; saved failures keep B1. No exclusions.'}
        output.mkdir(parents=True); atomic_json(output / 'evaluation.json', report)
        atomic_json(output / 'canonical_inputs_private.json', rows)
        print('Admission metrics: variant micro-F1 macro-F1 precision recall')
        for row in results:
            if row['unit'] == 'admission': print(row['variant'], *[f'{row[k]:.5f}' for k in ev.METRICS])
        print('Evaluation:', output)
        return int(not complete or not all(c['accounting_complete'] for c in costs.values()))


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    prep = sub.add_parser('prepare')
    prep.add_argument('--source', type=Path, default=DEFAULT_SOURCE)
    prep.add_argument('--development-recovery', type=Path, required=True)
    prep.add_argument('--study-dir', type=Path, required=True)
    prep.add_argument('--c08-url', default='http://127.0.0.1:6546/v1')
    prep.add_argument('--c24-url', default='http://127.0.0.1:6548/v1')
    prep.add_argument('--cov8-url', default='http://127.0.0.1:6547/v1')
    for name in ('worker','status','launch','evaluate'):
        cmd = sub.add_parser(name); cmd.add_argument('--study-dir',type=Path,required=True)
        if name == 'worker':
            cmd.add_argument('--arm',choices=ARMS,required=True); cmd.add_argument('--preflight',action='store_true')
        if name == 'launch': cmd.add_argument('--session',default='clh_benchmark')
        if name == 'evaluate': cmd.add_argument('--output-dir',type=Path,required=True)
    args = parser.parse_args()
    if args.command == 'prepare': prepare(args); return 0
    root = args.study_dir.resolve()
    if args.command == 'worker': return worker(root,args.arm,args.preflight)
    if args.command == 'launch': launch(root,args.session); return 0
    if args.command == 'evaluate': return evaluate(root,args.output_dir.resolve())
    for arm in ARMS: print(json.dumps(status(root,arm)),flush=True)
    return 0


if __name__ == '__main__': raise SystemExit(main())

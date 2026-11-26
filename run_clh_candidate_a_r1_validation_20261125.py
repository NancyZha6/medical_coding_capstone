"""Frozen validation-only R1 followed by status-triggered bounded-audit recovery.

No test inference, gold-guided retries, source edits, server/GPU management.
Use prepare offline, then run. Existing successes are resumed, not regenerated.
"""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import time
import uuid

import httpx

from clh_refinement.data import Failure, atomic_json, digest, prediction_projection, prepare
from clh_refinement.client import now, usage_summary
from clh_refinement.run import load_record
from clh_refinement.protocol import audit_messages
from clh_refinement_v2a_r1.client import ModelClient
from clh_refinement_v2a_r1.pipeline import refine, runtime_case
from clh_refinement_v2a_r1.reference import OfficialRetriever
from clh_refinement_v2a_r1.reference import canonical_codes
from clh_refinement_v2a_r1.run import DEFAULTS, ROOT as R1_ROOT, make_config, summarize as r1_summary
from clh_candidate_a_r1_recovery import RecoveryClient, CONCISE, diagnose

METHOD = 'clh_candidate_a_r1_validation_with_frozen_recovery_20261125'
EXPECTED = (121, 59, 59)
MANIFEST_SHA256 = '6f3f7c7439cdfef0fffcc69183225cf1dfc98acaa8ab0720fd3be1d13ee2e7b0'
BASELINE_PROJECTION_HASH = '391912ede4634263d9bc328f9667817854d48a3413fb3ac0020ffbc9a685d2e6'
PROJECT = Path(__file__).resolve().parent
RELEASE = PROJECT / 'clh_candidate_a_r1_validation_20261125.sources.json'
INPUTS = {
    'predictions': '/PHShome/yz705/research/codeseeker/experiments/agentic-system/mdace-qwen-structured-qwen_structured_full_YT4o2aC3/e3b8eddc158d36b5b5619e764aa60ecc/assign_responses.json',
    'notes': '/scratch/yz705/projects/CLH_reproduction/data/mdace/processed/mdace_notes.parquet',
    'manifest': '/scratch/yz705/mdace_identifier_manifest_20261109_200102/identifier_manifest_patient60_20_20_seed1.csv',
}
V1_VIEW = '/scratch/yz705/clh_refinement_validation_v1_2NOiN8r1/recovery/combined_canonical'
FATAL = {'invalid_checkpoint', 'ambiguous_request', 'transport_error', 'http_error',
         'thinking_enabled', 'model_error', 'context_configuration', 'verifier_attempt_exhausted'}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify_release():
    release = json.loads(RELEASE.read_text())
    if release.get('method') != METHOD:
        raise Failure('release', 'Wrong validation release')
    for name, expected in release['sources'].items():
        if sha(PROJECT / name) != expected:
            raise Failure('release_changed', f'Frozen dependency differs: {name}')
    return release


def check_cohort(cases, cohort):
    counts = (len(cases), len({c['hadm_id'] for c in cases.values()}),
              len({c['subject_id'] for c in cases.values()}))
    if counts != EXPECTED or cohort.get('split') != 'validation' or any(
            c['split'] != 'validation' or len(c['notes']) != 1 for c in cases.values()):
        raise Failure('split_guard', f'Expected validation-only {EXPECTED}; got {counts}')
    if tuple(cohort[k] for k in ('selected_notes', 'selected_admissions', 'selected_patients')) != counts:
        raise Failure('split_guard', 'Cohort metadata disagrees with runtime cases')


def records(folder, config, cases):
    return {aid: load_record(folder / 'records' / f'{aid}.json', digest(config), digest(case))
            for aid, case in cases.items() if (folder / 'records' / f'{aid}.json').exists()}


def check_v1_inputs(view, cases, reference):
    """Compare runtime membership/notes/baseline only; no gold file is read."""
    from clh_refinement import METHOD as V1_METHOD
    old = json.loads((view / 'config.json').read_text())
    previous = json.loads((view / 'runtime_cases.json').read_text())
    if old['settings']['split'] != 'validation' or old.get('method') not in {
            V1_METHOD, 'clh_refinement_combined_format_only_evaluation_view_v1'} or set(previous) != set(cases):
        raise Failure('comparison_scope', 'Expected matched frozen V1 validation runtime inputs')
    for aid, case in cases.items():
        prev = previous[aid]
        if digest(prev) != old['input_hashes'][aid] or any(case[k] != prev[k] for k in
                ('aid', 'note_id', 'hadm_id', 'subject_id', 'split')) or digest(case['notes']) != digest(prev['notes']):
            raise Failure('comparison_scope', 'V1 validation membership/source note differs')
        if canonical_codes(case['predicted_codes'], reference.bank) != canonical_codes(prev['predicted_codes'], reference.bank):
            raise Failure('comparison_scope', 'V1 baseline predictions differ')
    return {'config_hash': digest(old), 'runtime_cases_sha256': sha(view / 'runtime_cases.json')}


def save_config(folder, config, cases, prompts):
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / 'config.json'
    if path.exists() and json.loads(path.read_text()) != config:
        raise Failure('configuration_changed', 'Settings/source/prompts/inputs changed; use a new experiment')
    if path.exists():
        if json.loads((folder / 'runtime_cases.json').read_text()) != cases or any(
                (folder / f'{key}_prompt.txt').read_text() != text for key, text in prompts.items()):
            raise Failure('invalid_checkpoint', 'Saved runtime cases or prompt snapshots changed')
    if not path.exists() and any(folder.iterdir()):
        raise Failure('output_location', 'New phase directory must be empty')
    atomic_json(path, config)
    atomic_json(folder / 'runtime_cases.json', cases)
    for key, text in prompts.items():
        (folder / f'{key}_prompt.txt').write_text(text)
    for name in ('records', 'attempts', 'stages', 'sessions'):
        (folder / name).mkdir(exist_ok=True)
    r1_summary(folder, config, cases)


def recoverable(folder, aid, record):
    if record.get('error_kind') != 'truncated':
        return False
    attempts = [json.loads(p.read_text()) for p in (folder / 'attempts').glob(f'{aid}_*.json')]
    return bool(attempts) and all(a.get('stage') == 'audit' and a.get('status') == 'truncated' and
        (a.get('raw_response') or {}).get('choices') and all(c.get('finish_reason') == 'length'
        for c in a['raw_response']['choices']) for a in attempts)


def phase(folder, config, cases, prompts, reference, *, recovery=False, preflight=False):
    prior = records(folder, config, cases)
    if recovery and any(r['status'] != 'ok' for r in prior.values()):
        raise Failure('inspect_recovery_failure', 'Recorded recovery failed; inspect it before more generation')
    if len(prior) == len(cases):
        return  # A completed phase must not add idle inference time on resume/report.
    settings = config['settings']
    factory = RecoveryClient if recovery else ModelClient
    client = factory(folder, settings, digest(config))
    session = {'mode': 'preflight' if preflight else 'inference', 'started_utc': now()}
    path = folder / 'sessions' / f'{uuid.uuid4().hex}.json'
    atomic_json(path, session)
    started, stopped, failures = time.monotonic(), None, 0
    try:
        plans = []
        for aid, case in cases.items():
            if aid in prior:  # Base failure has a separate frozen recovery namespace.
                continue
            if preflight:
                work = runtime_case(case, reference)
                plans.append({'aid': aid, **client.plan(audit_messages(work, reference, prompts['auditor']),
                    16384 if recovery else settings['initial_output_tokens'])})
                continue
            try:
                result = refine(case, reference, client, prompts, settings)
            except Failure as exc:
                if exc.kind in {'invalid_checkpoint', 'ambiguous_request'}:
                    raise
                result = {'status': 'fallback_after_failure', 'error_kind': exc.kind, 'error': str(exc),
                          'baseline_codes': case['predicted_codes'],
                          'validity_codes': runtime_case(case, reference)['predicted_codes'],
                          'final_codes': case['predicted_codes'], 'audit': None, 'proposals': None,
                          'evidence_verification': {}, 'changes': []}
                failures += 1
                if recovery or exc.kind in FATAL or failures >= settings['max_failed_notes']:
                    stopped = exc.kind
            row = {**result, 'aid': aid, 'config_hash': digest(config), 'input_hash': digest(case)}
            row['record_hash'] = digest(row)
            atomic_json(folder / 'records' / f'{aid}.json', row)
            print(json.dumps({'phase': 'recovery' if recovery else 'base', 'aid': aid,
                              'status': row['status'], 'error_kind': row.get('error_kind')}), flush=True)
            if stopped:
                break
        if preflight:
            atomic_json(folder / 'preflight_plan.json', {'config_hash': digest(config), 'audit': plans,
                'dynamic_preflight': 'Full Controller/Verifier input tokenized before every generation; no note truncation'})
    except (Failure, httpx.HTTPError) as exc:
        stopped = exc.kind if isinstance(exc, Failure) else type(exc).__name__
        session['error'] = str(exc)
    finally:
        client.close()
        session.update(finished_utc=now(), elapsed_seconds=time.monotonic() - started, stopped=stopped)
        atomic_json(path, session)
        r1_summary(folder, config, cases)
    if stopped:
        raise Failure(stopped, f'Inspect {folder}; successful checkpoints and all attempts are preserved')


def combined(output, base_config, cases):
    base = output / 'base'
    original = records(base, base_config, cases)
    recovered = {}
    recovery = output / 'recovery'
    if (recovery / 'config.json').exists():
        rc = json.loads((recovery / 'config.json').read_text())
        if rc.get('method') != METHOD + '_recovery' or rc['base_config_hash'] != digest(base_config):
            raise Failure('invalid_checkpoint', 'Recovery namespace does not belong to this validation run')
        subset = {a: cases[a] for a in rc['aids']}
        recovered = records(recovery, rc, subset)
        for aid in recovered:
            if aid not in original or original[aid]['status'] == 'ok' or not recoverable(base, aid, original[aid]):
                raise Failure('recovery_scope', 'Only confirmed original Auditor truncation can be recovered')
    final = {a: recovered[a] if a in recovered and recovered[a]['status'] == 'ok' else original.get(a)
             for a in cases}
    components = {}
    for name, folder in [('base', base), ('recovery', recovery)]:
        if not folder.exists():
            continue
        usage = usage_summary(folder)
        sessions = [json.loads(p.read_text()) for p in (folder / 'sessions').glob('*.json')]
        components[name] = {**usage,
            'inference_session_seconds_sum': sum(s.get('elapsed_seconds', 0) for s in sessions if s['mode'] == 'inference'),
            'unfinished_sessions': sum('finished_utc' not in s for s in sessions)}
    good = sum(r is not None and r['status'] == 'ok' for r in final.values())
    summary = {'method': METHOD, 'split': 'validation', 'cohort': base_config['cohort'],
        'completed_notes': good, 'failed_or_incomplete': len(cases) - good,
        'not_run': sum(r is None for r in final.values()),
        'base_completed_notes': sum(r['status'] == 'ok' for r in original.values()),
        'recovered_notes': sum(r['status'] == 'ok' for r in recovered.values()),
        'accounting_complete': all(c['accounting_complete'] for c in components.values()),
        'unfinished_sessions': sum(c['unfinished_sessions'] for c in components.values()),
        'recorded_api_tokens_all_attempts': {k: sum(c['recorded_api_tokens_all_attempts'][k] for c in components.values())
            for k in ('prompt_tokens', 'completion_tokens', 'total_tokens')},
        'inference_session_seconds_sum': sum(c['inference_session_seconds_sum'] for c in components.values()),
        'components': components, 'gold_in_runtime': False,
        'scope': 'Validation refinement and all recorded failed/recovery attempts only; excludes CLH baseline, development, pilots and gold-error analysis.',
        'fallback_policy': 'Every missing/failed note retains original baseline and stays explicitly incomplete.'}
    predictions = []
    for aid, case in cases.items():
        r = final[aid]
        predictions.append({**{k: case[k] for k in ('aid', 'note_id', 'hadm_id', 'subject_id', 'split')},
            'output': r['final_codes'] if r else case['predicted_codes'],
            'status': r['status'] if r else 'not_run', 'fallback_to_baseline': r is None or r['status'] != 'ok',
            'source': 'recovery' if aid in recovered and recovered[aid]['status'] == 'ok' else 'base',
            'source_record_hash': r['record_hash'] if r else None})
    atomic_json(output / 'predictions.json', predictions)
    atomic_json(output / 'summary.json', summary)
    return summary, final


def prepare_validation(args):
    release = verify_release()
    settings = {**DEFAULTS, **{k: str(getattr(args, k).resolve()) for k in INPUTS},
                'split': 'validation', 'all_notes': True, 'aids': None}
    if sha(settings['manifest']) != MANIFEST_SHA256:
        raise Failure('manifest_changed', 'Expected the fixed patient-level split manifest')
    if digest(prediction_projection(settings['predictions'])) != BASELINE_PROJECTION_HASH:
        raise Failure('baseline_changed', 'Expected the frozen Qwen no-thinking CLH predictions')
    cases, cohort = prepare(settings)
    check_cohort(cases, cohort)
    reference = OfficialRetriever()
    prompts = {name: (R1_ROOT / 'prompts' / f'{name}.txt').read_text() for name in ('auditor', 'controller', 'verifier')}
    config = make_config(settings, cases, cohort, reference, prompts)
    config.update(method=METHOD, release_sources=release['sources'],
        validation_policy={'base': 'Unchanged R1 prompts, generation, routing, candidates and evidence gate',
            'recovery_trigger': 'Only execution failure with Auditor-only truncated/length attempts; never gold or score',
            'recovery': {'method': 'clh_candidate_a_r1_bounded_audit_recovery_20261125',
                         'audit_initial_tokens': 16384, 'audit_max_tokens': 30000, 'audit_max_attempts': 2,
                         'prompt_appendix_hash': digest(CONCISE), 'verifier_requests_per_note': 1},
            'unsupported_failure': 'Stop or retain explicit baseline fallback; no silent exclusion/retry policy change',
            'primary_unit': 'Admission union across these evaluated notes',
            'primary_metrics': ['f1_micro', 'f1_macro', 'precision', 'recall'],
            'historical_split_disclosure': 'Existing retrospective patient split retained. Earlier baseline technical pilots included current test patients; do not describe the full historical workflow as untouched.'})
    return config, cases, prompts, reference


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=['prepare', 'preflight', 'run', 'report'])
    p.add_argument('--output-dir', type=Path, required=True)
    for key, default in INPUTS.items():
        p.add_argument('--' + key, type=Path, default=Path(default))
    p.add_argument('--v1-view-dir', type=Path, default=Path(V1_VIEW))
    p.add_argument('--evaluation-dir', type=Path)
    args = p.parse_args()
    os.umask(0o077)
    config, cases, prompts, reference = prepare_validation(args)
    comparison_inputs = check_v1_inputs(args.v1_view_dir.resolve(), cases, reference)
    output = args.output_dir.resolve()
    if any(output == getattr(args, key).resolve() or output in getattr(args, key).resolve().parents for key in INPUTS):
        raise Failure('output_location', 'Output directory must not contain/overwrite any source input')
    if not (output / 'validation_protocol.json').exists() and output.exists() and any(output.iterdir()):
        raise Failure('output_location', 'Use a new empty validation directory')
    output.mkdir(parents=True, exist_ok=True)
    with (output / '.validation.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        protocol = {'method': METHOD, 'config_hash': digest(config),
                    'v1_view_dir': str(args.v1_view_dir.resolve()),
                    'v1_runtime_inputs': comparison_inputs,
                    'release_sha256': sha(RELEASE), 'validation_policy': config['validation_policy']}
        path = output / 'validation_protocol.json'
        if path.exists() and json.loads(path.read_text()) != protocol:
            raise Failure('configuration_changed', 'Validation protocol changed; keep the frozen experiment intact')
        atomic_json(path, protocol)
        base = output / 'base'
        save_config(base, config, cases, prompts)
        print(json.dumps({'method': METHOD, 'cohort': config['cohort'], 'gold_in_runtime': False}), flush=True)
        stopped = None
        try:
            if args.action == 'prepare':
                print('Offline preparation passed; no model/server requests sent.', flush=True)
            elif args.action == 'preflight':
                phase(base, config, cases, prompts, reference, preflight=True)
            elif args.action == 'run':
                phase(base, config, cases, prompts, reference, preflight=True)
                phase(base, config, cases, prompts, reference)
                original = records(base, config, cases)
                if len(original) != len(cases):
                    raise Failure('partial_run', 'Base pass incomplete; resume unchanged run before recovery')
                selected = {a: c for a, c in cases.items() if original[a]['status'] != 'ok' and recoverable(base, a, original[a])}
                if selected:
                    rp = {**prompts, 'auditor': prompts['auditor'] + CONCISE}
                    rc = {**config, 'method': METHOD + '_recovery', 'base_config_hash': digest(config),
                          'aids': list(selected), 'input_hashes': {a: digest(c) for a, c in selected.items()},
                          'prompt_hash': digest(rp), 'cohort': {**config['cohort'], 'selected_notes': len(selected),
                          'selected_admissions': len({c['hadm_id'] for c in selected.values()}),
                          'selected_patients': len({c['subject_id'] for c in selected.values()})}}
                    recovery = output / 'recovery'
                    save_config(recovery, rc, selected, rp)
                    atomic_json(recovery / 'base_audit_diagnostics.json', {a: diagnose([
                        json.loads(p.read_text()) for p in (base / 'attempts').glob(f'{a}_*.json')]) for a in selected})
                    phase(recovery, rc, selected, rp, reference, recovery=True, preflight=True)
                    phase(recovery, rc, selected, rp, reference, recovery=True)
        except (Failure, httpx.HTTPError) as exc:
            stopped = exc.kind if isinstance(exc, Failure) else type(exc).__name__
            print(json.dumps({'stopped': stopped, 'error': str(exc)}), flush=True)
        finally:
            summary, final = combined(output, config, cases)
            print(json.dumps(summary, indent=2), flush=True)
        complete = not summary['failed_or_incomplete'] and summary['accounting_complete'] and not summary['unfinished_sessions']
        if args.action == 'report' or (args.action == 'run' and complete and not stopped):
            from clh_candidate_a_r1_validation_evaluate import evaluate
            evaluation = (args.evaluation_dir or output / 'evaluation').resolve()
            evaluate(output, config, cases, final, summary, args.v1_view_dir.resolve(), evaluation, PROJECT)
        return int(bool(stopped or (args.action in {'run', 'report'} and not complete)))


if __name__ == '__main__':
    raise SystemExit(main())

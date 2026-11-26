"""Versioned, gold-blind recovery of audit truncation; original R1 is read-only.

CLI: prepare|preflight|run|report --base-dir BASE --output-dir NEW_DIR.
Report is a separate gold-aware operation. Run never imports its evaluator.
"""
from collections import Counter
from copy import deepcopy
import argparse
import csv
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import time
import uuid

import httpx

from clh_refinement.data import Failure, atomic_json, digest, prepare
from clh_refinement.client import now, usage_summary
from clh_refinement.run import load_record
from clh_refinement.protocol import audit_messages
from clh_refinement_v2a_r1 import METHOD as BASE_METHOD
from clh_refinement_v2a_r1.client import ModelClient
from clh_refinement_v2a_r1.pipeline import refine, runtime_case
from clh_refinement_v2a_r1.reference import OfficialRetriever
from clh_refinement_v2a_r1.run import make_config, ROOT as BASE_ROOT

METHOD = 'clh_candidate_a_r1_bounded_audit_recovery_20261125'
CONCISE = '''

Recovery serialization policy (same full note and clinical review):
Return one complete JSON object, not prose or repeated drafts. All original
predicted codes still require coverage. Review both directions over the WHOLE
note; do not truncate or skip clinical text. Preserve uncertainty faithfully.
Select up to six most relevant unique passage IDs per coverage/issue, and up
to four per attribute. Do not enumerate every occurrence of the same evidence.
Coverage reasons <=300 characters; issue reasons <=450; clinical concepts <=200;
summary <=700; each coding uncertainty <=160. These limits bound explanations,
not the number of final codes. At most 12 distinct issues, as before. Complete
the JSON within the output budget. Never omit an existing coverage key, invent
evidence, or mark an uncertain diagnosis clear merely to finish serialization.
'''


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def frozen_files(base):
    names = ['config.json', 'runtime_cases.json', 'summary.json']
    paths = [base / n for n in names]
    paths += list(base.glob('*_prompt.txt'))
    for folder in ('records', 'attempts', 'stages', 'sessions'):
        paths += list((base / folder).glob('*.json'))
    return {str(p.relative_to(base)): sha(p) for p in sorted(paths)}


def bounded_schema(schema):
    """Keep the exact R1 fields/enums/coverage; bound open-ended serialization."""
    result = deepcopy(schema)
    defs = result['$defs']
    for name, field, maximum in (
        ('Coverage', 'reason', 300), ('EvidenceIssue', 'reason', 450),
        ('EvidenceIssue', 'clinical_concept', 200), ('EvidenceIssue', 'issue_id', 8),
    ):
        defs[name]['properties'][field]['maxLength'] = maximum
    result['properties']['text_review_summary']['maxLength'] = 700
    for name in ('Coverage', 'EvidenceIssue'):
        defs[name]['properties']['evidence_refs']['maxItems'] = 6
    defs['ClinicalEvidence']['properties']['coding_uncertainties']['items']['maxLength'] = 160
    # Repeating valid predicted-code strings cannot make an affected-code list infinite.
    affected = defs['EvidenceIssue']['properties']['affected_codes']
    affected['maxItems'] = len(result['properties']['coverage']['properties'])
    return result


def check_bounds(value, schema, definitions):
    """Enforce the additional request constraints locally, without trimming data."""
    if '$ref' in schema:
        return check_bounds(value, definitions[schema['$ref'].split('/')[-1]], definitions)
    if isinstance(value, str) and len(value) > schema.get('maxLength', len(value)):
        raise Failure('response_schema', 'Audit exceeds the frozen serialization length bound')
    if isinstance(value, list):
        if len(value) > schema.get('maxItems', len(value)):
            raise Failure('response_schema', 'Audit exceeds the frozen serialization array bound')
        for item in value:
            check_bounds(item, schema.get('items', {}), definitions)
    if isinstance(value, dict):
        for key, item in value.items():
            child = schema.get('properties', {}).get(key, {})
            check_bounds(item, child, definitions)


class RecoveryClient(ModelClient):
    def call(self, aid, stage, make_messages, schema, validator):
        if stage != 'audit':
            return super().call(aid, stage, make_messages, schema, validator)
        constrained = bounded_schema(schema)

        def validate(content):
            result = validator(content)  # Unchanged R1 clinical/evidence validator first.
            check_bounds(json.loads(content), constrained, constrained['$defs'])
            return result

        old = self.settings
        self.settings = {**old, 'initial_output_tokens': 16384,
                         'max_output_tokens': 30000, 'max_attempts': 2}
        try:
            return super().call(aid, stage, make_messages, constrained, validate)
        finally:
            self.settings = old


def diagnose(attempts):
    """Only structural metadata; no clinical snippets or truncated JSON repair."""
    result = []
    for a in sorted(attempts, key=lambda r: r.get('started_utc', '')):
        choices = (a.get('raw_response') or {}).get('choices', [])
        content = ''.join((c.get('message') or {}).get('content') or '' for c in choices)
        result.append({k: a.get(k) for k in ('stage', 'status', 'retry_index', 'max_tokens', 'usage')})
        result[-1].update(finish_reasons=[c.get('finish_reason') for c in choices],
                          output_characters=len(content))
    return result


def load_base(base, reference):
    config = json.loads((base / 'config.json').read_text())
    if config.get('method') != BASE_METHOD or config['settings']['split'] != 'development':
        raise Failure('base_scope', 'Expected the unchanged R1 development run')
    if config.get('gold_in_runtime') is not False:
        raise Failure('base_scope', 'Runtime must be gold-blind')
    cases, cohort = prepare(config['settings'])  # Projects only aid/output from predictions.
    prompts = {k: (BASE_ROOT / 'prompts' / f'{k}.txt').read_text()
               for k in ('auditor', 'controller', 'verifier')}
    if make_config(config['settings'], cases, cohort, reference, prompts) != config:
        raise Failure('configuration_changed', 'Base sources/prompts/reference/inputs no longer match')
    if json.loads((base / 'runtime_cases.json').read_text()) != cases:
        raise Failure('invalid_checkpoint', 'Saved base cases changed')
    records = {a: load_record(base / 'records' / f'{a}.json', digest(config), digest(c))
               for a, c in cases.items()}
    for stage, text in prompts.items():
        if (base / f'{stage}_prompt.txt').read_text() != text:
            raise Failure('invalid_checkpoint', 'Base prompt snapshot changed')
    accounting = usage_summary(base)
    sessions = [json.loads(p.read_text()) for p in (base / 'sessions').glob('*.json')]
    if not accounting['accounting_complete'] or any('finished_utc' not in s for s in sessions):
        raise Failure('ambiguous_request', 'Inspect unfinished base sessions/requests or missing usage first')
    summary = json.loads((base / 'summary.json').read_text())
    if summary['completed_notes'] != sum(r['status'] == 'ok' for r in records.values()):
        raise Failure('invalid_checkpoint', 'Base summary and records disagree')
    failed = {a: c for a, c in cases.items() if records[a]['status'] != 'ok'}
    if not failed:
        raise Failure('nothing_to_recover', 'No unsuccessful records')
    diagnostics = {}
    for aid in failed:
        attempts = [json.loads(p.read_text()) for p in (base / 'attempts').glob(f'{aid}_*.json')]
        if records[aid].get('error_kind') != 'truncated' or not attempts:
            raise Failure('unsupported_recovery', 'This recovery only handles confirmed Auditor truncation')
        if any(a.get('stage') != 'audit' or a.get('status') != 'truncated' or
               not (a.get('raw_response') or {}).get('choices') or
               any(c.get('finish_reason') != 'length' for c in a['raw_response']['choices'])
               for a in attempts):
            raise Failure('unsupported_recovery', 'Inspect non-truncated/non-audit attempts separately')
        diagnostics[aid] = diagnose(attempts)
    return config, cases, records, failed, prompts, diagnostics


def recovered_records(output, config, cases):
    return {a: load_record(output / 'records' / f'{a}.json', digest(config), digest(c))
            for a, c in cases.items() if (output / 'records' / f'{a}.json').exists()}


def summarize(base, output, config, cases, originals):
    recovered = recovered_records(output, config, cases)
    b, n = usage_summary(base), usage_summary(output)
    sessions = [json.loads(p.read_text()) for p in (output / 'sessions').glob('*.json')]
    old = json.loads((base / 'summary.json').read_text())
    complete = sum(r['status'] == 'ok' for r in originals.values()) + sum(
        r['status'] == 'ok' for r in recovered.values())
    new_seconds = sum(s.get('elapsed_seconds', 0) for s in sessions if s['mode'] == 'inference')
    summary = {
        'method': METHOD, 'base_dir': str(base), 'cohort': old['cohort'],
        'recovery_notes': len(cases), 'combined_completed_notes': complete,
        'combined_failed_or_incomplete': len(originals) - complete,
        'base_api_tokens_all_attempts': b['recorded_api_tokens_all_attempts'],
        'recovery_api_tokens_all_attempts': n['recorded_api_tokens_all_attempts'],
        'recorded_api_tokens_all_attempts': {k: b['recorded_api_tokens_all_attempts'][k] +
            n['recorded_api_tokens_all_attempts'][k] for k in b['recorded_api_tokens_all_attempts']},
        'base_inference_session_seconds_sum': old['inference_session_seconds_sum'],
        'recovery_inference_session_seconds_sum': new_seconds,
        'inference_session_seconds_sum': old['inference_session_seconds_sum'] + new_seconds,
        'accounting_complete': b['accounting_complete'] and n['accounting_complete'],
        'sent_attempts_without_usage': b['sent_attempts_without_usage'] + n['sent_attempts_without_usage'],
        'unfinished_requests': b['unfinished_requests'] + n['unfinished_requests'],
        'unfinished_recovery_sessions': sum('finished_utc' not in s for s in sessions),
        'gold_in_runtime': False,
        'scope': 'Original R1 development plus all recovery attempts; excludes earlier pilots, CLH baseline and gold analysis.',
        'policy': '354-style base successes untouched; only execution failures get bounded serialization recovery. Mixed-policy cohort, not a rerun of every note.'}
    atomic_json(output / 'summary.json', summary)
    return summary, recovered


def overlay_rows(rows, recovered):
    result = deepcopy(rows)
    for row in result:
        r = recovered.get(row['aid'])
        if r and r['status'] == 'ok':
            if row['status'] == 'ok':
                raise Failure('recovery_scope', 'A successful original record cannot be replaced')
            row['refined'], row['status'] = r['final_codes'], 'ok'
    if not set(recovered).issubset({r['aid'] for r in rows}):
        raise Failure('recovery_scope', 'Recovery contains an unselected note')
    return result


def report(base, output, config, cases, originals, summary, recovered, evaluation_dir, v1_view, project_root):
    # Gold-aware modules are imported only by this separate, offline reporting action.
    from clh_refinement.evaluate import load_evaluation, metrics, changes, clh_metrics_function
    from clh_refinement_v2a_r1.evaluate import admission_union_extra
    from clh_refinement_v2a_r1.reference import canonical_codes
    from clh_refinement import METHOD as V1_METHOD
    from clh_refinement.data import code_list

    settings = config['base_settings']
    rows, _, partial = load_evaluation(base, Path(settings['predictions']), Path(settings['manifest']))
    rows = overlay_rows(rows, recovered)
    bank = OfficialRetriever().bank
    fields = ['baseline', 'validity', 'refined']
    for row in rows:
        for key in fields + ['gold']:
            row[key] = canonical_codes(code_list(row[key]), bank)
    v1 = None
    if v1_view:
        v1_config = json.loads((v1_view / 'config.json').read_text())
        if v1_config['settings']['split'] != 'development' or v1_config['method'] not in {
            V1_METHOD, 'clh_refinement_combined_format_only_evaluation_view_v1'}:
            raise Failure('comparison_scope', 'Expected frozen V1 development view')
        old, _, _ = load_evaluation(v1_view, Path(v1_config['settings']['predictions']), Path(v1_config['settings']['manifest']))
        lookup = {r['aid']: r for r in old}
        old_cases = json.loads((v1_view / 'runtime_cases.json').read_text())
        all_cases = json.loads((base / 'runtime_cases.json').read_text())
        for row in rows:
            prev = lookup.get(row['aid'])
            if not prev or prev['status'] != 'ok' or any(prev[k] != row[k] for k in ('hadm_id', 'subject_id', 'split')):
                raise Failure('comparison_scope', 'V1 cohort/status mismatch')
            if any(canonical_codes(prev[k], bank) != row[k] for k in ('baseline', 'gold')) or digest(
                    old_cases[row['aid']]['notes']) != digest(all_cases[row['aid']]['notes']):
                raise Failure('comparison_scope', 'V1 note/baseline/gold mismatch')
            row['v1_refined'] = canonical_codes(prev['refined'], bank)
        fields.append('v1_refined')
        v1 = {'path': str(v1_view), 'config_sha256': sha(v1_view / 'config.json')}
    clh = clh_metrics_function(project_root) if project_root else None
    results, comparisons, metric_differences = [], [], []
    for unit, sample in [('note', rows), ('admission', admission_union_extra(rows, fields))]:
        for field in fields:
            result = {'unit': unit, 'variant': field, 'units': len(sample), **metrics(sample, field),
                      'paired_changes_from_baseline': changes(sample, field)}
            if clh:
                result['original_clh_monitor'] = clh(sample, field)
                for key in ('f1_micro', 'f1_macro', 'precision', 'recall'):
                    if not math.isclose(result[key], result['original_clh_monitor'][key],
                                        rel_tol=1e-5, abs_tol=1e-6):
                        metric_differences.append({'unit': unit, 'variant': field, 'metric': key,
                            'exact': result[key], 'original_clh': result['original_clh_monitor'][key]})
            results.append(result)
        if v1_view:
            comparisons.append({'unit': unit, 'comparison': 'R1_plus_recovery_minus_frozen_V1',
                'paired_changes': changes([{**r, 'baseline': r['v1_refined']} for r in sample], 'refined'),
                'metric_differences': {k: metrics(sample, 'refined')[k] - metrics(sample, 'v1_refined')[k]
                    for k in ('f1_micro', 'f1_macro', 'precision', 'recall')}})
    provenance = {a: {'source': str(output / 'records' / f'{a}.json') if a in recovered and recovered[a]['status'] == 'ok'
                     else str(base / 'records' / f'{a}.json'),
                     'source_record_hash': (recovered[a] if a in recovered and recovered[a]['status'] == 'ok' else r)['record_hash']}
                  for a, r in originals.items()}
    d = {'method': METHOD + '_combined_separate_evaluation', 'recovery_config_hash': digest(config),
         'complete_inference': all(r['status'] == 'ok' for r in rows),
         'selected_notes': len(rows), 'selected_admissions': len({r['hadm_id'] for r in rows}),
         'status_counts': dict(Counter(r['status'] for r in rows)), 'partial_admissions': partial,
         'resources': summary, 'results': results, 'candidate_A_vs_V1': comparisons, 'v1_comparison': v1,
         'metric_universe_differences': metric_differences,
         'normalization_policy': 'Same pinned FY2022 formatting for every variant and gold; unknown codes retained.',
         'macro_policy': 'Exclude TN-only labels, as in the original CLH.',
         'scope': 'Individual evaluated notes; union predicted and reference codes by admission; no sequencing.',
         'recovery_policy': config['policy'], 'source_records': provenance}
    evaluation_dir.mkdir(parents=True, exist_ok=False)
    atomic_json(evaluation_dir / 'canonical_evaluation_inputs_private.json', rows)
    atomic_json(evaluation_dir / 'evaluation.json', d)
    with (evaluation_dir / 'metrics.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=['unit', 'variant', 'units', 'TP', 'FP', 'FN',
            'f1_micro', 'f1_macro', 'precision', 'recall'], extrasaction='ignore')
        writer.writeheader()
        writer.writerows(results)
    print('Complete inference:', d['complete_inference'])
    print('variant        micro-F1  macro-F1  precision  recall')
    for r in results:
        if r['unit'] == 'admission':
            print(f"{r['variant']:14s} " + ' '.join(f'{r[k]:.4f}' for k in ('f1_micro', 'f1_macro', 'precision', 'recall')))
    print('Evaluation:', evaluation_dir)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=['prepare', 'preflight', 'run', 'report'])
    p.add_argument('--base-dir', type=Path, required=True)
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--evaluation-dir', type=Path)
    p.add_argument('--v1-view-dir', type=Path)
    p.add_argument('--clh-project-root', type=Path)
    a = p.parse_args()
    os.umask(0o077)
    base, output = a.base_dir.resolve(), a.output_dir.resolve()
    if base == output or base in output.parents or output in base.parents:
        raise Failure('output_location', 'Recovery must be outside the original run directory')
    output.mkdir(parents=True, exist_ok=True)
    if not (output / 'config.json').exists() and any(output.iterdir()):
        raise Failure('output_location', 'New recovery directory must be empty')
    with (output / '.lock').open('a') as lock, (base / '.lock').open('r') as source_lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(source_lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
        ref = OfficialRetriever()
        old, all_cases, originals, cases, prompts, diagnostics = load_base(base, ref)
        prompts = {**prompts, 'auditor': prompts['auditor'] + CONCISE}
        settings = old['settings']
        config = {'method': METHOD, 'base_dir': str(base), 'base_fingerprints': frozen_files(base),
                  'base_settings': settings, 'settings': settings, 'aids': list(cases),
                  'input_hashes': {aid: digest(c) for aid, c in cases.items()},
                  'code_hash': sha(__file__), 'prompt_hash': digest(prompts),
                  'policy': {'selection': 'execution failure only; confirmed audit truncation',
                             'audit_initial_tokens': 16384, 'audit_max_tokens': 30000, 'audit_max_attempts': 2,
                             'serialization': 'same R1 schema with bounded explanatory strings and evidence lists',
                             'unchanged': 'whole note, coverage keys, clinical rules, candidate ranking/limit, controller and verifier',
                             'clinical_rounds': 1, 'verifier_requests_per_note': 1},
                  'gold_in_runtime': False, 'generation': old['generation']}
        path = output / 'config.json'
        if path.exists() and json.loads(path.read_text()) != config:
            raise Failure('configuration_changed', 'Frozen base or recovery changed; do not edit hashes')
        atomic_json(path, config)
        for folder in ('records', 'attempts', 'stages', 'sessions'):
            (output / folder).mkdir(exist_ok=True)
        atomic_json(output / 'runtime_cases.json', cases)
        atomic_json(output / 'base_audit_diagnostics.json', diagnostics)
        for stage, text in prompts.items():
            (output / f'{stage}_prompt.txt').write_text(text)
        print(json.dumps({'recovery_aids': list(cases), 'preserved_successes': sum(
            r['status'] == 'ok' for r in originals.values()), 'gold_in_runtime': False}, indent=2), flush=True)
        if a.action in {'prepare', 'report'}:
            summary, recovered = summarize(base, output, config, cases, originals)
            if a.action == 'report':
                report(base, output, config, cases, originals, summary, recovered,
                       (a.evaluation_dir or output / 'evaluation').resolve(),
                       a.v1_view_dir.resolve() if a.v1_view_dir else None,
                       a.clh_project_root.resolve() if a.clh_project_root else None)
            print(json.dumps(summary, indent=2))
            return 0 if a.action == 'prepare' else int(bool(summary['combined_failed_or_incomplete'] or
                not summary['accounting_complete'] or summary['unfinished_recovery_sessions']))
        recovered = recovered_records(output, config, cases)
        # A failed recovery is inspected, not repeatedly rerun with a fresh attempt budget.
        if any(r['status'] != 'ok' for r in recovered.values()):
            raise Failure('inspect_recovery_failure', 'Recovery already failed; inspect its attempt before further generation')
        session = {'mode': 'preflight' if a.action == 'preflight' else 'inference', 'started_utc': now()}
        session_path = output / 'sessions' / f'{uuid.uuid4().hex}.json'
        atomic_json(session_path, session)
        started = time.monotonic()
        stopped = None
        client = RecoveryClient(output, settings, digest(config))
        try:
            for aid, case in cases.items():
                if aid in recovered:
                    continue
                if a.action == 'preflight':
                    work = runtime_case(case, ref)
                    client.settings = {**settings, 'max_output_tokens': 30000}
                    plan = client.plan(audit_messages(work, ref, prompts['auditor']), 16384)
                    atomic_json(output / f'{aid}_preflight.json', plan)
                    client.settings = settings
                    print(json.dumps({'aid': aid, **plan}), flush=True)
                    continue
                try:
                    result = refine(case, ref, client, prompts, settings)
                except Failure as exc:
                    if exc.kind in {'invalid_checkpoint', 'ambiguous_request'}:
                        raise
                    stopped = exc.kind
                    result = {'status': 'fallback_after_failure', 'error_kind': exc.kind, 'error': str(exc),
                              'final_codes': case['predicted_codes'], 'changes': []}
                row = {**result, 'aid': aid, 'config_hash': digest(config), 'input_hash': digest(case)}
                row['record_hash'] = digest(row)
                atomic_json(output / 'records' / f'{aid}.json', row)
                print(json.dumps({'aid': aid, 'status': row['status'], 'error_kind': row.get('error_kind')}), flush=True)
                if stopped:
                    break
        except (Failure, httpx.HTTPError) as exc:
            stopped = exc.kind if isinstance(exc, Failure) else type(exc).__name__
            session['error'] = str(exc)
        finally:
            client.close()
            session.update(finished_utc=now(), elapsed_seconds=time.monotonic() - started, stopped=stopped)
            atomic_json(session_path, session)
            summary, _ = summarize(base, output, config, cases, originals)
            if frozen_files(base) != config['base_fingerprints']:
                raise Failure('base_modified', 'Original run changed during recovery')
        print(json.dumps(summary, indent=2))
        return int(bool(stopped or not summary['accounting_complete'] or
                        (a.action == 'run' and summary['combined_failed_or_incomplete'])))


if __name__ == '__main__':
    raise SystemExit(main())

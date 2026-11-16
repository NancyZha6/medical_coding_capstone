"""Combined exports from independently validated base and recovery records."""
from collections import Counter
import json

from gold_error_analysis.data import atomic_json, jsonl
from gold_error_analysis.protocol import ERROR_TYPES, UNCLASSIFIED
from gold_error_analysis.report import csv_rows, recorded_usage


def usage_totals(attempts):
    valid = [u for a in attempts if (u := recorded_usage(a.get('usage'))) is not None]
    totals = {k: sum(u[k] for u in valid) for k in ('prompt_tokens','completion_tokens','total_tokens')}
    unknown = sum(bool(a.get('inference_sent')) and recorded_usage(a.get('usage')) is None for a in attempts)
    return totals, unknown


def export(output, base, config, cases, cohort, originals, recovered, invalid, base_attempts):
    combined = dict(originals)
    combined.update(recovered)
    issues, admissions, fp, fn, checks, assessments = (Counter() for _ in range(6))
    rows, admission_rows = [], []
    for aid, case in cases.items():
        record = combined.get(aid)
        analysis = record['analysis'] if record else None
        mapped = {}
        if analysis:
            admissions.update({i['error_type'] for i in analysis['issues']})
            for issue in analysis['issues']:
                kind = issue['error_type']
                issues[kind] += 1
                checks[issue['verification']['status']] += 1
                assessments[issue['assessment']] += 1
                for item in issue['difference_items']:
                    mapped[item['difference_id']] = issue
                    (fp if item['kind']=='FP' else fn)[kind] += 1
        admission_rows.append({'admission_id': aid, 'subject_id': case['subject_id'], 'split': 'development',
            'note_ids': [n['note_id'] for n in case['notes']],
            'status': analysis['classification_status'] if analysis else 'incomplete',
            'record_origin': 'base_run' if aid in originals else 'recovery' if aid in recovered else '',
            'issue_groups': len(analysis['issues']) if analysis else 0})
        for item in case['differences']:
            issue = mapped.get(item['difference_id'])
            rows.append({'admission_id': aid, **item, 'record_status': 'completed' if analysis else 'incomplete',
                         'issue_id': issue['issue_id'] if issue else '',
                         'error_type': issue['error_type'] if issue else '',
                         'assessment': issue['assessment'] if issue else '',
                         'verification_status': issue['verification']['status'] if issue else '',
                         'reason': issue['reason'] if issue else ''})
    attempts = [json.loads(p.read_text()) for p in (output/'attempts').glob('*.json')]
    base_tokens, base_unknown = usage_totals(base_attempts)
    extra_tokens, extra_unknown = usage_totals(attempts)
    total_tokens = {k: base_tokens[k]+extra_tokens[k] for k in base_tokens}
    base_sessions = [json.loads(p.read_text()) for p in (base/'sessions').glob('*.json')]
    sessions = [json.loads(p.read_text()) for p in (output/'sessions').glob('*.json')]
    taxonomy = [{'error_type': t, 'issue_groups': issues[t], 'unique_admissions': admissions[t],
                 'FP_difference_items': fp[t], 'FN_difference_items': fn[t]}
                for t in ERROR_TYPES+[UNCLASSIFIED]]
    result = {'method': config['method'], 'base_run': str(base), 'recovery_run': str(output), 'cohort': cohort,
        'selected_admissions': len(cases), 'completed_admissions': len(combined),
        'base_valid_admissions': len(originals), 'recovered_admissions': len(recovered),
        'model_analyzed_admissions': sum(r['metadata']['source'] not in {'deterministic_exact_match','deterministic_reference_checks'} for r in combined.values()),
        'recovery_source_counts': dict(Counter(r['metadata']['source'] for r in recovered.values())),
        'deterministic_NA_admissions': sum(r['analysis']['classification_status']=='NA_no_code_difference' for r in combined.values()),
        'failed_or_incomplete': len(cases)-len(combined),
        'missing_admission_ids': [a for a in cases if a not in combined], 'invalid_recovery_records': invalid,
        'covered_difference_items': sum(fp.values())+sum(fn.values()),
        'unclassified_difference_items': fp[UNCLASSIFIED]+fn[UNCLASSIFIED],
        'total_explanation_groups': sum(issues.values()), 'taxonomy_counts': taxonomy,
        'verification_status_counts': dict(checks), 'assessment_counts': dict(assessments),
        'base_tokens_all_attempts': base_tokens, 'recovery_tokens_all_attempts': extra_tokens,
        'tokens_all_recorded_attempts': total_tokens,
        'sent_attempts_without_usage': base_unknown+extra_unknown,
        'base_inference_session_wall_seconds_sum': sum(s.get('elapsed_seconds',0) for s in base_sessions if s['mode']=='inference'),
        'recovery_inference_session_wall_seconds_sum': sum(s.get('elapsed_seconds',0) for s in sessions if s['mode']=='inference'),
        'recovery_offline_session_wall_seconds_sum': sum(s.get('elapsed_seconds',0) for s in sessions if s['mode']=='offline'),
        'recovery_preflight_session_wall_seconds_sum': sum(s.get('elapsed_seconds',0) for s in sessions if s['mode']=='preflight'),
        'unfinished_sessions': sum('finished_utc' not in s for s in base_sessions+sessions),
        'notes': 'Base files and validators are unchanged. Offline repairs alter only an inconsistent unary replacement flag, '
                 'with original response and explicit patch provenance retained. No missing differences are filled by a default label. '
                 'New API requests use a required assignment map; converted results pass the original full validator. '
                 'Offline-replayed API usage is already in base tokens and is not added again. Pilot costs are not included. '
                 'UNCLASSIFIED is an unresolved explanation, not an execution failure. Missing usage/time remains unknown.'}
    result['inference_session_wall_seconds_sum'] = result['base_inference_session_wall_seconds_sum'] + result['recovery_inference_session_wall_seconds_sum']
    atomic_json(output/'combined_summary.json', result)
    jsonl(output/'combined_results.jsonl', [dict(combined[a], record_origin='base_run' if a in originals else 'recovery') for a in cases if a in combined])
    csv_rows(output/'combined_taxonomy_counts.csv', taxonomy, list(taxonomy[0]))
    csv_rows(output/'combined_admission_summary.csv', admission_rows, list(admission_rows[0]))
    csv_rows(output/'combined_difference_classification.csv', rows,
             ['admission_id','difference_id','kind','code','record_status','issue_id','error_type','assessment','verification_status','reason'])
    return result

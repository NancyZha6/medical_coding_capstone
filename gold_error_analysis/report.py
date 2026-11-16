"""Offline record replay, per-difference export and explicit counting units."""
from collections import Counter
import csv
import json

from .data import Failure, atomic_json, digest, jsonl
from .protocol import ERROR_TYPES, UNCLASSIFIED, deterministic_analysis, schema, validate_content


def recorded_usage(value):
    """Do not silently turn absent, partial or invalid API accounting into zero."""
    keys = ('prompt_tokens', 'completion_tokens', 'total_tokens')
    if not isinstance(value, dict):
        return None
    if any(type(value.get(key)) is not int or value[key] < 0 for key in keys):
        return None
    if value['prompt_tokens'] + value['completion_tokens'] != value['total_tokens']:
        return None
    return {key: value[key] for key in keys}


def choice_content(raw):
    choices = raw.get('choices')
    if not isinstance(choices, list) or len(choices) != 1:
        raise Failure('response_schema', 'Expected exactly one response choice')
    choice = choices[0]
    if choice.get('finish_reason') == 'length':
        raise Failure('truncated', 'Response reached its output limit')
    if choice.get('finish_reason') != 'stop':
        raise Failure('finish_reason', 'Response did not finish normally')
    message = choice.get('message') or {}
    reasoning_tokens = ((raw.get('usage') or {}).get('completion_tokens_details') or {}).get('reasoning_tokens')
    if message.get('reasoning_content') or message.get('reasoning') or reasoning_tokens:
        raise Failure('thinking_enabled', 'Unexpected thinking output')
    return message.get('content')


def validate_records(output, config, cases):
    valid, invalid = {}, {}
    for path in sorted((output / 'records').glob('*.json')):
        try:
            row = json.loads(path.read_text())
            admission = path.stem
            if admission not in cases or row['metadata']['admission_id'] != admission:
                raise Failure('record_error', 'Unexpected record ID')
            meta = row['metadata']
            if meta['config_hash'] != digest(config) or meta['input_hash'] != digest(cases[admission]):
                raise Failure('record_error', 'Record fingerprint mismatch')
            if not cases[admission].get('model_differences', cases[admission]['differences']):
                source = 'deterministic_reference_checks' if cases[admission]['differences'] else 'deterministic_exact_match'
                if meta['source'] != source or row['analysis'] != deterministic_analysis(cases[admission]):
                    raise Failure('record_error', 'Invalid deterministic record')
            else:
                attempt = json.loads((output / 'attempts' / f"{meta['attempt_id']}.json").read_text())
                if (meta['source'] != 'llm_gold_informed' or attempt['status'] != 'ok'
                        or attempt['admission_id'] != admission or attempt['config_hash'] != digest(config)
                        or attempt['input_hash'] != digest(cases[admission])
                        or attempt['schema_hash'] != digest(schema(cases[admission]))):
                    raise Failure('record_error', 'Attempt provenance mismatch')
                analysis, wire = validate_content(choice_content(attempt['raw_response']), cases[admission])
                if (digest(analysis) != digest(row['analysis']) or digest(wire) != digest(row['wire_analysis'])
                        or attempt.get('usage') != attempt['raw_response'].get('usage')
                        or meta.get('usage') != attempt.get('usage')):
                    raise Failure('record_error', 'Result differs from original raw-response replay')
            valid[admission] = row
        except (Failure, ValueError, KeyError, TypeError, AttributeError, OSError):
            invalid[path.stem] = 'Record failed source/schema/provenance replay'
    return valid, invalid


def csv_rows(path, rows, fields):
    temp = path.with_suffix(path.suffix + '.tmp')
    with temp.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v) if isinstance(v, (list, dict)) else v for k, v in row.items()})
    temp.replace(path)


def summarize(output, config, cases, cohort):
    valid, invalid = validate_records(output, config, cases)
    attempts = [json.loads(p.read_text()) for p in sorted((output / 'attempts').glob('*.json'))]
    sessions = [json.loads(p.read_text()) for p in (output / 'sessions').glob('*.json')]
    issues, admission_types, fp_types, fn_types = Counter(), Counter(), Counter(), Counter()
    assessment, reference, statuses, verification, type_verification = Counter(), Counter(), Counter(), Counter(), Counter()
    item_rows, case_rows = [], []
    for admission, case in cases.items():
        record = valid.get(admission)
        analysis = record['analysis'] if record else None
        mapped = {}
        if analysis:
            statuses[analysis['classification_status']] += 1
            admission_types.update({i['error_type'] for i in analysis['issues']})
            for issue in analysis['issues']:
                kind = issue['error_type']
                issues[kind] += 1
                assessment[issue['assessment']] += 1
                reference[issue['reference_status']] += 1
                verification[issue['verification']['status']] += 1
                type_verification[(kind, issue['verification']['status'])] += 1
                for item in issue['difference_items']:
                    mapped[item['difference_id']] = issue
                    (fp_types if item['kind'] == 'FP' else fn_types)[kind] += 1
        case_rows.append({'admission_id': admission, 'subject_id': case['subject_id'],
                          'split': 'development', 'note_ids': [n['note_id'] for n in case['notes']],
                          'notes': len(case['notes']),
                          'FP_items': sum(d['kind'] == 'FP' for d in case['differences']),
                          'FN_items': sum(d['kind'] == 'FN' for d in case['differences']),
                          'classification_status': analysis['classification_status'] if analysis else 'pending_or_failed',
                          'issue_groups': len(analysis['issues']) if analysis else 0})
        for item in case['differences']:
            issue = mapped.get(item['difference_id'])
            item_rows.append({'admission_id': admission, **item,
                              'record_status': 'completed' if analysis else 'pending_or_failed',
                              'issue_id': issue['issue_id'] if issue else '',
                              'error_type': issue['error_type'] if issue else '',
                              'is_replacement': issue['is_replacement'] if issue else '',
                              'assessment': issue['assessment'] if issue else '',
                              'reference_status': issue['reference_status'] if issue else '',
                              'verification_status': issue['verification']['status'] if issue else '',
                              'rule_refs': issue['rule_refs'] if issue else [],
                              'reason': issue['reason'] if issue else ''})
    token_keys = ('prompt_tokens', 'completion_tokens', 'total_tokens')
    usable_usage = [u for a in attempts if (u := recorded_usage(a.get('usage'))) is not None]
    usage = {k: sum(u[k] for u in usable_usage) for k in token_keys}
    attempted_ids = {a['admission_id'] for a in attempts}
    taxonomy = [{'error_type': kind, 'issue_groups': issues[kind], 'unique_admissions': admission_types[kind],
                 'FP_difference_items': fp_types[kind], 'FN_difference_items': fn_types[kind],
                 'automatic_validity_checks': type_verification[(kind, 'automated_code_validity_check')],
                 'automatic_conditional_code_set_checks': type_verification[(kind, 'automated_code_set_check')],
                 'rule_grounded_model_assessments': type_verification[(kind, 'rule_grounded_model_assessment')],
                 'other_model_assessments': type_verification[(kind, 'model_assessment')]}
                for kind in ERROR_TYPES + [UNCLASSIFIED]]
    result = {'method': config['method'], 'scope': 'development / baseline evaluated notes / admission unions',
              'cohort': cohort, 'selected_admissions': len(cases),
              'selected_notes': sum(len(c['notes']) for c in cases.values()),
              'selected_difference_admissions': sum(bool(c['differences']) for c in cases.values()),
              'selected_FP_items': sum(d['kind'] == 'FP' for c in cases.values() for d in c['differences']),
              'selected_FN_items': sum(d['kind'] == 'FN' for c in cases.values() for d in c['differences']),
              'completed_admissions': len(valid), 'failed_or_incomplete': len(cases) - len(valid),
              'not_attempted_admissions': sum(a not in valid and a not in attempted_ids for a in cases),
              'attempted_but_incomplete_admissions': sum(a not in valid and a in attempted_ids for a in cases),
              'model_analyzed_admissions': sum(r['metadata']['source'] == 'llm_gold_informed' for r in valid.values()),
              'deterministic_NA_admissions': statuses['NA_no_code_difference'],
              'deterministic_check_only_admissions': sum(r['metadata']['source'] == 'deterministic_reference_checks' for r in valid.values()),
              'classification_status_counts': dict(statuses), 'invalid_records': invalid,
              'missing_admission_ids': [a for a in cases if a not in valid],
              'total_explanation_groups': sum(issues.values()), 'taxonomy_counts': taxonomy,
              'covered_difference_items': sum(fp_types.values()) + sum(fn_types.values()),
              'unclassified_difference_items': fp_types[UNCLASSIFIED] + fn_types[UNCLASSIFIED],
              'assessment_counts': dict(assessment), 'reference_status_counts': dict(reference),
              'verification_status_counts': dict(verification), 'official_reference': config.get('official_reference'),
              'precomputed_automatic_issue_counts': dict(Counter(i['error_type'] for c in cases.values()
                                                               for i in c.get('automatic_issues', []))),
              'tokens_this_experiment_all_attempts': usage,
              'sent_attempts_without_usage': sum(bool(a.get('inference_sent')) and recorded_usage(a.get('usage')) is None for a in attempts),
              'attempt_failure_counts': dict(Counter(a['status'] for a in attempts if a['status'] != 'ok')),
              'inference_session_wall_seconds_sum': sum(s.get('elapsed_seconds', 0) for s in sessions if s['mode'] == 'inference'),
              'preflight_session_wall_seconds_sum': sum(s.get('elapsed_seconds', 0) for s in sessions if s['mode'] == 'preflight'),
              'unfinished_sessions': sum('finished_utc' not in s for s in sessions),
              'interpretation': 'Gold-informed retrospective classification, not independent error detection or coding correction. Difference items, issue groups and unique admissions have separate denominators. Completed UNCLASSIFIED is an explicit unresolved explanation, not an execution failure. E07 validity is checked against the official FY2022 April snapshot. Automated E06 checks are conditional code-set checks; rule-grounded model assessments do not independently verify clinical applicability. No prior run usage included; missing usage is unknown; wall time excludes idle gaps and offline reports.'}
    atomic_json(output / 'summary.json', result)
    atomic_json(output / 'validation_report.json', {k: result[k] for k in ('selected_admissions', 'completed_admissions', 'failed_or_incomplete', 'invalid_records', 'missing_admission_ids')})
    jsonl(output / 'results.jsonl', [valid[a] for a in cases if a in valid])
    jsonl(output / 'raw_responses.jsonl', attempts)
    audit = [{'admission_id': a, **r} for a, c in cases.items()
             for r in c.get('reference_context', {}).get('code_checks', [])]
    csv_rows(output / 'code_validity_audit.csv', audit,
             ['admission_id', 'original_code', 'normalized_code', 'status', 'description', 'release',
              'source_file', 'source_sha256', 'source_url', 'in_prediction', 'in_reference'])
    csv_rows(output / 'taxonomy_counts.csv', taxonomy, list(taxonomy[0]))
    csv_rows(output / 'admission_summary.csv', case_rows, list(case_rows[0]))
    csv_rows(output / 'difference_classification.csv', item_rows,
             ['admission_id', 'difference_id', 'kind', 'code', 'record_status', 'issue_id', 'error_type',
              'is_replacement', 'assessment', 'reference_status', 'verification_status', 'rule_refs', 'reason'])
    return result

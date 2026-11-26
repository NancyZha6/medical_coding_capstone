"""Separate offline gold-aware validation evaluation and matched V1 comparison."""
import csv
import json
import math
from pathlib import Path

from clh_refinement import METHOD as V1_METHOD
from clh_refinement.data import Failure, atomic_json, digest, code_list
from clh_refinement.evaluate import load_evaluation, metrics, changes, clh_metrics_function
from clh_refinement_v2a_r1.evaluate import admission_union_extra
from clh_refinement_v2a_r1.reference import OfficialRetriever, canonical_codes


def evaluate(output, config, cases, final, summary, v1_view, destination, project_root=None):
    settings = config['settings']
    rows, _, partial = load_evaluation(output / 'base', Path(settings['predictions']), Path(settings['manifest']))
    for row in rows:
        record = final[row['aid']]
        row['refined'] = code_list(record['final_codes']) if record else cases[row['aid']]['predicted_codes']
        row['status'] = record['status'] if record else 'not_run'
    ref = OfficialRetriever()
    fields = ['baseline', 'validity', 'refined', 'v1_refined']
    for row in rows:
        for key in ('baseline', 'validity', 'refined', 'gold'):
            row[key] = canonical_codes(row[key], ref.bank)
    old = json.loads((v1_view / 'config.json').read_text())
    if old['settings']['split'] != 'validation' or old.get('method') not in {
            V1_METHOD, 'clh_refinement_combined_format_only_evaluation_view_v1'}:
        raise Failure('comparison_scope', 'Expected the frozen V1 validation run/view')
    previous, _, old_partial = load_evaluation(v1_view, Path(old['settings']['predictions']), Path(old['settings']['manifest']))
    lookup = {r['aid']: r for r in previous}
    old_cases = json.loads((v1_view / 'runtime_cases.json').read_text())
    if set(lookup) != set(cases) or partial or old_partial:
        raise Failure('comparison_scope', 'V1 and R1 must cover the same complete validation cohort')
    for row in rows:
        prev = lookup[row['aid']]
        if prev['status'] != 'ok' or any(prev[k] != row[k] for k in ('hadm_id', 'note_id', 'subject_id', 'split')):
            raise Failure('comparison_scope', 'V1 membership/status mismatch')
        if any(canonical_codes(prev[k], ref.bank) != row[k] for k in ('baseline', 'gold')) or digest(
                old_cases[row['aid']]['notes']) != digest(cases[row['aid']]['notes']):
            raise Failure('comparison_scope', 'V1 and R1 notes/baseline/gold differ')
        row['v1_refined'] = canonical_codes(prev['refined'], ref.bank)
    clh = clh_metrics_function(project_root) if project_root else None
    results, paired, differences = [], [], []
    for unit, sample in [('note', rows), ('admission', admission_union_extra(rows, fields))]:
        for field in fields:
            result = {'unit': unit, 'variant': field, 'units': len(sample), **metrics(sample, field),
                      'paired_changes_from_baseline': changes(sample, field)}
            if clh:
                result['original_clh_monitor'] = clh(sample, field)
                for key in ('f1_micro', 'f1_macro', 'precision', 'recall'):
                    if not math.isclose(result[key], result['original_clh_monitor'][key], rel_tol=1e-5, abs_tol=1e-6):
                        differences.append({'unit': unit, 'variant': field, 'metric': key,
                            'exact': result[key], 'original_clh': result['original_clh_monitor'][key]})
            results.append(result)
        paired.append({'unit': unit, 'comparison': 'R1_with_frozen_recovery_minus_V1',
            'paired_changes': changes([{**r, 'baseline': r['v1_refined']} for r in sample], 'refined'),
            'metric_differences': {k: metrics(sample, 'refined')[k] - metrics(sample, 'v1_refined')[k]
                for k in ('f1_micro', 'f1_macro', 'precision', 'recall')}})
    sources = {a: {'record_hash': r['record_hash'] if r else None,
                  'config_hash': r['config_hash'] if r else None} for a, r in final.items()}
    report = {'method': config['method'] + '_separate_evaluation', 'runtime_config_hash': digest(config),
        'complete_inference': all(r['status'] == 'ok' for r in rows), 'selected_notes': len(rows),
        'selected_admissions': len({r['hadm_id'] for r in rows}), 'partial_admissions': partial,
        'normalization_policy': 'Pinned FY2022 formatting equally for all predictions/gold; unknown strings retained.',
        'macro_policy': 'Exclude TN-only labels, matching CLH.', 'scope': 'Single evaluated note inputs; admission union, no sequencing.',
        'resources': summary, 'results': results, 'candidate_A_vs_V1': paired,
        'v1_view': str(v1_view), 'v1_config_hash': digest(old), 'source_records': sources,
        'metric_universe_differences': differences, 'input_digest': digest(rows)}
    if destination.exists():
        saved = json.loads((destination / 'evaluation.json').read_text())
        if saved != report:
            raise Failure('evaluation_exists', 'Report changed; use a fresh --evaluation-dir')
    else:
        destination.mkdir(parents=True)
        atomic_json(destination / 'canonical_evaluation_inputs_private.json', rows)
        atomic_json(destination / 'evaluation.json', report)
        with (destination / 'metrics.csv').open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=['unit', 'variant', 'units', 'TP', 'FP', 'FN',
                'f1_micro', 'f1_macro', 'precision', 'recall'], extrasaction='ignore')
            writer.writeheader()
            writer.writerows(results)
    final_summary = {**summary, 'evaluation_file': str(destination / 'evaluation.json'),
        'primary_admission_metrics': [r for r in results if r['unit'] == 'admission'],
        'candidate_A_vs_V1': [r for r in paired if r['unit'] == 'admission'],
        'four_metrics_match_original_clh': not differences if clh else None}
    atomic_json(output / 'validation_summary.json', final_summary)
    print('Complete inference:', report['complete_inference'])
    print('variant        micro-F1  macro-F1  precision  recall')
    for row in results:
        if row['unit'] == 'admission':
            print(f"{row['variant']:14s} " + ' '.join(f'{row[k]:.4f}' for k in ('f1_micro', 'f1_macro', 'precision', 'recall')))
    print('Validation summary:', output / 'validation_summary.json')
    return report

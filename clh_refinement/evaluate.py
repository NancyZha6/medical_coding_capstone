"""Separate gold-aware evaluator; never imported by the runtime agents."""
import argparse
from collections import Counter, OrderedDict, defaultdict
import csv
import hashlib
import json
import os
from pathlib import Path
import sys

from .data import Failure, atomic_json, code_list, digest, manifest_rows
from .run import load_record


def metrics(rows, field):
    counts = Counter()
    labels = defaultdict(Counter)
    exact = 0
    for row in rows:
        predicted, gold = set(row[field]), set(row['gold'])
        tp, fp, fn = predicted & gold, predicted - gold, gold - predicted
        exact += predicted == gold
        for kind, values in [('TP', tp), ('FP', fp), ('FN', fn)]:
            counts[kind] += len(values)
            for code in values:
                labels[code][kind] += 1
    tp, fp, fn = (counts[k] for k in ('TP', 'FP', 'FN'))
    ratio = lambda x, y: x/y if y else 0.0
    return {**{k: counts[k] for k in ('TP', 'FP', 'FN')},
            'precision': ratio(tp, tp+fp), 'recall': ratio(tp, tp+fn),
            'f1_micro': ratio(2*tp, 2*tp+fp+fn),
            'f1_macro': sum(ratio(2*c['TP'], 2*c['TP']+c['FP']+c['FN']) for c in labels.values()) / max(1, len(labels)),
            'accuracy': exact/len(rows) if rows else None,
            'prediction-bias-ratio': (tp+fp)/(tp+fn) if tp+fn else None,
            'specificity': None,
            'definition': 'Exact unordered sets; macro excludes TN-only labels. Specificity requires the original CLH universe.'}


def changes(rows, field):
    totals = Counter()
    for row in rows:
        old, new, gold = set(row['baseline']), set(row[field]), set(row['gold'])
        totals['corrected_FP'] += len((old-gold)-new)
        totals['corrected_FN'] += len((gold-old) & new)
        totals['new_FP'] += len((new-old)-gold)
        totals['deleted_TP'] += len((old-new) & gold)
        totals['changed_units'] += old != new
    return {k: totals[k] for k in ('corrected_FP', 'corrected_FN', 'new_FP', 'deleted_TP', 'changed_units')}


def admission_union(rows):
    grouped = {}
    for row in rows:
        admission = grouped.setdefault(row['hadm_id'], {**{k: row[k] for k in ('hadm_id', 'subject_id', 'split')},
                                                      **{k: set() for k in ('baseline', 'validity', 'refined', 'gold')}})
        for k in ('baseline', 'validity', 'refined', 'gold'):
            admission[k].update(row[k])
    return list(grouped.values())


def load_evaluation(run_dir, predictions_path, manifest_path):
    config = json.loads((run_dir/'config.json').read_text())
    cases = json.loads((run_dir/'runtime_cases.json').read_text())
    if set(cases) != set(config['aids']) or any(digest(c) != config['input_hashes'][a] for a, c in cases.items()):
        raise Failure('invalid_checkpoint', 'Runtime cases changed')
    manifest = manifest_rows(manifest_path)
    members = {r['aid']: r for r in manifest}
    raw = json.loads(predictions_path.read_text())
    lookup = {str(r['aid']): r for r in raw}
    if len(lookup) != len(raw) or set(lookup) != set(members):
        raise Failure('input_error', 'Gold prediction file and full manifest do not match')
    rows, statuses = [], Counter()
    from .reference import OfficialRetriever
    ref = OfficialRetriever()
    for aid, case in cases.items():
        if any(case[k] != members[aid][k] for k in ('aid', 'note_id', 'hadm_id', 'subject_id', 'split')):
            raise Failure('input_error', 'Evaluation manifest differs from runtime membership')
        baseline = code_list(lookup[aid]['output'])
        if baseline != case['predicted_codes']:
            raise Failure('input_error', 'Evaluation baseline differs from the frozen runtime input')
        path = run_dir / 'records' / f'{aid}.json'
        record = load_record(path, digest(config), digest(case)) if path.exists() else None
        status = record['status'] if record else 'not_run'
        statuses[status] += 1
        rows.append({**{k: case[k] for k in ('aid', 'note_id', 'hadm_id', 'subject_id', 'split')},
                     'baseline': baseline, 'validity': ref.valid_only(baseline),
                     'refined': code_list(record['final_codes']) if record else baseline,
                     'gold': code_list(lookup[aid]['targets']), 'status': status})
    selected_admissions = {r['hadm_id'] for r in rows}
    partial = sum(any(r['hadm_id'] == a and r['aid'] not in cases for r in manifest) for a in selected_admissions)
    return rows, statuses, partial


def clh_metrics_function(root):
    """Use the actual existing CLH monitor when requested; no replacement metric implementation."""
    sys.path.insert(0, str(root / 'src'))
    sys.path.insert(0, str(root / 'experiments'))
    import utils as clh_utils
    import torch
    trie = clh_utils.build_icd_trie(year=2022)
    labels = OrderedDict((code, index) for index, code in enumerate(sorted(trie.lookup), start=1))
    def get(rows, field):
        monitor = clh_utils.TrieClassificationMonitor(trie=labels)
        monitor.update(target_inputs=[list(r['gold']) for r in rows], pred_inputs=[list(r[field]) for r in rows])
        return {k: v.item() if isinstance(v, torch.Tensor) else v for k, v in monitor.get().items()}
    return get


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-dir', type=Path, required=True)
    p.add_argument('--predictions', type=Path, required=True, help='Gold-bearing baseline file; evaluator only')
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--clh-project-root', type=Path, help='Use the original CLH monitor for all seven metrics')
    args = p.parse_args()
    os.umask(0o077)
    rows, statuses, partial = load_evaluation(args.run_dir, args.predictions, args.manifest)
    runtime_config = json.loads((args.run_dir/'config.json').read_text())
    clh = clh_metrics_function(args.clh_project_root.resolve()) if args.clh_project_root else None
    results = []
    for level, sample in [('note', rows), ('admission', admission_union(rows))]:
        for field in ('baseline', 'validity', 'refined'):
            result = {'unit': level, 'variant': field, 'units': len(sample), **metrics(sample, field)}
            result['paired_changes_from_baseline'] = changes(sample, field)
            if clh:
                result['original_clh_monitor'] = clh(sample, field)
            results.append(result)
    summary = {'method': 'separate_gold_aware_refinement_evaluation_v1', 'status_counts': dict(statuses),
               'runtime_mode': runtime_config['settings']['mode'], 'runtime_config_hash': digest(runtime_config),
               'complete_inference': all(r['status'] == 'ok' for r in rows),
               'partial_admissions': partial, 'selected_notes': len(rows),
               'scope': 'Same selected evaluated notes for all variants; partial-admission pilot unions are not full-cohort results.',
               'fallback_policy': 'All unresolved/missing notes retain baseline; none are excluded from metrics.',
               'macro_policy': 'Exclude TN-only labels, as in CLH. The original CLH monitor is separately reported when requested.',
               'resources': json.loads((args.run_dir/'summary.json').read_text()),
               'predictions_file_sha256': hashlib.sha256(args.predictions.read_bytes()).hexdigest(),
               'results': results}
    args.output_dir.mkdir(parents=True, exist_ok=False)
    atomic_json(args.output_dir/'evaluation.json', summary)
    for level, sample in [('note', rows), ('admission', admission_union(rows))]:
        with (args.output_dir/f'{level}_paired_changes.csv').open('w', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=['unit_id', 'variant', 'corrected_FP', 'corrected_FN', 'new_FP', 'deleted_TP', 'changed_units'])
            writer.writeheader()
            for row in sample:
                for variant in ('validity', 'refined'):
                    writer.writerow({'unit_id': row.get('aid', row['hadm_id']), 'variant': variant, **changes([row], variant)})
    print(json.dumps({'status_counts': dict(statuses), 'partial_admissions': partial,
                      'metrics': [{k: r[k] for k in ('unit', 'variant', 'f1_micro', 'precision', 'recall')} for r in results]}, indent=2))
    print(f'Evaluation folder: {args.output_dir.resolve()}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

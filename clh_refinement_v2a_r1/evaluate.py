"""Separate gold-aware evaluator; identical normalization for all compared variants."""
import argparse
import csv
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path

from clh_refinement.data import Failure, atomic_json, digest
from clh_refinement import METHOD as V1_METHOD
from clh_refinement.evaluate import load_evaluation, admission_union, metrics, changes, clh_metrics_function
from . import METHOD
from .reference import OfficialRetriever, canonical_codes


def evaluate(run_dir, output, project_root=None, v1_view=None):
    config=json.loads((run_dir/'config.json').read_text())
    if config.get('method')!=METHOD or config['settings']['split']!='development':
        raise Failure('evaluation_scope','Expected a candidate-A development run')
    rows,statuses,partial=load_evaluation(run_dir,Path(config['settings']['predictions']),Path(config['settings']['manifest']))
    ref=OfficialRetriever();fields=['baseline','validity','refined']
    for row in rows:
        for field in fields+['gold']:row[field]=canonical_codes(row[field],ref.bank)
    source_comparison=None
    if v1_view:
        old=json.loads((v1_view/'config.json').read_text())
        if old['settings']['split']!='development' or old.get('method') not in {
            V1_METHOD,'clh_refinement_combined_format_only_evaluation_view_v1'}:
            raise Failure('evaluation_scope','V1 comparison must be the frozen V1 development run/view')
        previous,_,_=load_evaluation(v1_view,Path(old['settings']['predictions']),Path(old['settings']['manifest']))
        lookup={r['aid']:r for r in previous};current_cases=json.loads((run_dir/'runtime_cases.json').read_text())
        old_cases=json.loads((v1_view/'runtime_cases.json').read_text())
        for row in rows:
            if row['aid'] not in lookup or lookup[row['aid']]['status']!='ok':
                raise Failure('comparison_scope','V1 must have a successful record for every selected candidate-A note')
            prev=lookup[row['aid']]
            if (any(row[k]!=prev[k] for k in ['hadm_id','subject_id','split']) or
                canonical_codes(prev['baseline'],ref.bank)!=row['baseline'] or
                canonical_codes(prev['gold'],ref.bank)!=row['gold'] or
                digest(current_cases[row['aid']]['notes'])!=digest(old_cases[row['aid']]['notes'])):
                raise Failure('comparison_scope','V1 and A input notes/baseline/gold/splits differ')
            row['v1_refined']=canonical_codes(prev['refined'],ref.bank)
        fields.append('v1_refined')
        source_comparison={'view':str(v1_view),'config_sha256':hashlib.sha256((v1_view/'config.json').read_bytes()).hexdigest()}
    clh=clh_metrics_function(project_root) if project_root else None
    results=[];paired=[];differences=[]
    for unit,sample in [('note',rows),('admission',admission_union_extra(rows,fields))]:
        for field in fields:
            result={'unit':unit,'variant':field,'units':len(sample),**metrics(sample,field),
                    'paired_changes_from_baseline':changes(sample,field)}
            if clh:
                result['original_clh_monitor']=clh(sample,field)
                for key in ['f1_micro','f1_macro','precision','recall']:
                    if not math.isclose(result[key],result['original_clh_monitor'][key],rel_tol=1e-5,abs_tol=1e-6):
                        differences.append({'unit':unit,'variant':field,'metric':key,
                            'exact':result[key],'original_clh':result['original_clh_monitor'][key]})
            results.append(result)
        if v1_view:
            comparison=[{**r,'baseline':r['v1_refined']} for r in sample]
            paired.append({'unit':unit,'comparison':'candidate_A_minus_frozen_V1',
                           'paired_changes':changes(comparison,'refined'),
                           'metric_differences':{k:metrics(sample,'refined')[k]-metrics(sample,'v1_refined')[k]
                                                for k in ['f1_micro','f1_macro','precision','recall']}})
    resources=json.loads((run_dir/'summary.json').read_text())
    report={'method':METHOD+'_separate_evaluation','runtime_config_hash':digest(config),
        'selected_notes':len(rows),'selected_admissions':len({r['hadm_id'] for r in rows}),
        'partial_admissions':partial,'status_counts':dict(statuses),
        'complete_inference':all(r['status']=='ok' for r in rows),
        'normalization_policy':'Known FY2022 identities formatted after third character; same rule for all predictions and gold; unknown strings retained.',
        'scope':'Identical evaluated note inputs; note metrics and admission code union; no sequencing',
        'macro_policy':'Exclude TN-only labels, matching the existing CLH convention',
        'resources':resources,'results':results,'v1_comparison':source_comparison,
        'candidate_A_vs_V1':paired,'metric_universe_differences':differences,
        'input_digest':digest(rows)}
    if output.exists():raise Failure('evaluation_exists','Use a new evaluation directory; existing reports are immutable')
    output.mkdir(parents=True)
    atomic_json(output/'evaluation.json',report)
    atomic_json(output/'canonical_evaluation_inputs_private.json',rows)
    with (output/'metrics.csv').open('w',newline='') as f:
        keys=['unit','variant','units','TP','FP','FN','f1_micro','f1_macro','precision','recall']
        writer=csv.DictWriter(f,fieldnames=keys,extrasaction='ignore');writer.writeheader();writer.writerows(results)
    print(json.dumps({'complete_inference':report['complete_inference'],'partial_admissions':partial,
        'metrics':[{k:r[k] for k in ['unit','variant','f1_micro','f1_macro','precision','recall']} for r in results],
        'candidate_A_vs_V1':paired,'resources':resources},indent=2))
    return report


def admission_union_extra(rows, fields):
    grouped=admission_union(rows)
    if 'v1_refined' in fields:
        for group in grouped:
            group['v1_refined']=set().union(*(set(r['v1_refined']) for r in rows if r['hadm_id']==group['hadm_id']))
    return grouped


def main():
    os.umask(0o077)
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-dir',type=Path,required=True);p.add_argument('--output-dir',type=Path)
    p.add_argument('--clh-project-root',type=Path);p.add_argument('--v1-view-dir',type=Path)
    a=p.parse_args();root=a.run_dir.resolve()
    with (root/'.lock').open('r') as lock:
        fcntl.flock(lock,fcntl.LOCK_SH|fcntl.LOCK_NB)
        evaluate(root,(a.output_dir or root/'evaluation').resolve(),
                 a.clh_project_root.resolve() if a.clh_project_root else None,
                 a.v1_view_dir.resolve() if a.v1_view_dir else None)


if __name__=='__main__':main()

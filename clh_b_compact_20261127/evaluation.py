"""Separate gold-aware evaluation on identical note inputs and admission unions."""
import csv
import json
import math
from pathlib import Path

from clh_refinement.data import Failure, atomic_json, digest
from clh_refinement.evaluate import load_evaluation, metrics, changes, clh_metrics_function
from clh_refinement_b_20261126.evaluate import group
from clh_refinement_b_20261126.retrieval import Retriever
from clh_refinement_v2a_r1.reference import canonical_codes


def evaluate(cases,b1,b2,v1_view,resources,destination,project=None):
    if set(b1)!=set(cases) or set(b2)!=set(cases) or any(
        r['status']!='ok' for records in (b1,b2) for r in records.values()):
        raise Failure('incomplete_run','Both branches must complete every selected note')
    old=json.loads((v1_view/'config.json').read_text())
    prior,_,partial=load_evaluation(v1_view,Path(old['settings']['predictions']),Path(old['settings']['manifest']))
    lookup={r['aid']:r for r in prior};old_cases=json.loads((v1_view/'runtime_cases.json').read_text())
    if set(lookup)!=set(cases) or partial:
        raise Failure('comparison_scope','Expected the same complete split and note cohort')
    ref=Retriever();canon=lambda codes:canonical_codes(codes,ref.bank)
    rows=[]
    for aid,case in cases.items():
        prev=lookup[aid]
        if (prev['status']!='ok' or digest(case['notes'])!=digest(old_cases[aid]['notes'])
            or canon(prev['baseline'])!=case['predicted_codes']
            or any(prev[k]!=case[k] for k in ('note_id','hadm_id','subject_id','split'))):
            raise Failure('comparison_scope','V1 note, membership or baseline differs')
        rows.append({**{k:case[k] for k in ('aid','note_id','hadm_id','subject_id','split')},
            'gold':canon(prev['gold']),'baseline':canon(prev['baseline']),'validity':canon(prev['validity']),
            'v1':canon(prev['refined']),'b1':canon(b1[aid]['final_codes']),'b2':canon(b2[aid]['final_codes'])})
    fields=['baseline','validity','v1','b1','b2'];results=[];paired=[];differences=[]
    monitor=clh_metrics_function(project) if project else None
    for unit,sample in [('note',rows),('admission',group(rows,fields))]:
        for field in fields:
            result={'unit':unit,'variant':field,'units':len(sample),**metrics(sample,field)}
            if monitor:
                result['original_clh_monitor']=monitor(sample,field)
                for k in ('f1_micro','f1_macro','precision','recall'):
                    if not math.isclose(result[k],result['original_clh_monitor'][k],rel_tol=1e-5,abs_tol=1e-6):
                        differences.append({'unit':unit,'variant':field,'metric':k,
                            'exact':result[k],'original_clh':result['original_clh_monitor'][k]})
            results.append(result)
        for before,after in [('v1','b1'),('b1','b2'),('v1','b2')]:
            paired.append({'unit':unit,'comparison':after+'_minus_'+before,
                'changes':changes([{**r,'baseline':r[before]} for r in sample],after),
                'metric_differences':{k:metrics(sample,after)[k]-metrics(sample,before)[k]
                    for k in ('f1_micro','f1_macro','precision','recall')}})
    report={'complete_inference':True,'split':next(iter(cases.values()))['split'],
        'selected_notes':len(rows),'selected_admissions':len({r['hadm_id'] for r in rows}),
        'results':results,'paired_comparisons':paired,'resources':resources,
        'metric_universe_differences':differences,
        'scope':'Same evaluated notes, admission union; pinned FY2022 formatting for every method and gold; unknown codes retained; macro excludes TN-only labels'}
    if destination.exists():
        if json.loads((destination/'evaluation.json').read_text())!=report:
            raise Failure('evaluation_exists','Evaluation changed; retain the previous report and inspect')
    else:
        destination.mkdir(parents=True)
        atomic_json(destination/'evaluation.json',report)
        atomic_json(destination/'canonical_inputs_private.json',rows)
        with (destination/'metrics.csv').open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=['unit','variant','units','TP','FP','FN',
                'f1_micro','f1_macro','precision','recall'],extrasaction='ignore')
            writer.writeheader();writer.writerows(results)
    print('Admission-level metrics: variant micro-F1 macro-F1 precision recall',flush=True)
    for r in results:
        if r['unit']=='admission':
            print(r['variant'],*[f'{r[k]:.4f}' for k in ('f1_micro','f1_macro','precision','recall')],flush=True)
    print('Metrics:',destination/'metrics.csv',flush=True)
    return report


def evaluate_validation(root,project):
    from .study import load_study,branch_records,summarize
    config,cases,_,_=load_study(root);records={};resources={}
    for branch in ('b1','b2'):
        bc=json.loads((root/branch/'config.json').read_text())
        records[branch]=branch_records(root,branch,bc,cases)
        resources[branch]=summarize(root,branch,bc,cases)
        if not resources[branch]['accounting_complete'] or resources[branch]['unfinished_sessions']:
            raise Failure('accounting','Validation contains unconfirmed usage or unfinished sessions')
    resources['actual_new_tokens']={k:sum(resources[b]['new_api_tokens_all_attempts'][k] for b in ('b1','b2'))
        for k in ('prompt_tokens','completion_tokens','total_tokens')}
    evaluate(cases,records['b1'],records['b2'],Path(config['audit_view']),resources,root/'evaluation',project)
    return 0

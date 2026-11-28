"""Separate gold-aware same-cohort B1/B2/V1/R1 evaluation. Never imported by workers."""
import csv
import json
import math
from pathlib import Path

from clh_refinement.data import Failure, digest, atomic_json
from clh_refinement.evaluate import load_evaluation, metrics, changes, clh_metrics_function
from .study import load_study, branch_records, summarize, V1_VIEW
from .retrieval import Retriever
from clh_refinement_v2a_r1.reference import canonical_codes


def group(rows, fields):
    out={}
    for r in rows:
        x=out.setdefault(r['hadm_id'],{'hadm_id':r['hadm_id'],'subject_id':r['subject_id'],
            **{f:set() for f in fields+['gold']}})
        for f in fields+['gold']:x[f].update(r[f])
    return list(out.values())


def evaluate(root, project_root=None, r1_evaluation=None):
    config,cases,_,_=load_study(root);ref=Retriever()
    canon=lambda c:canonical_codes(c,ref.bank)
    view=Path(config['audit_view']);old=json.loads((view/'config.json').read_text())
    full,_,_=load_evaluation(view,Path(old['settings']['predictions']),Path(old['settings']['manifest']))
    lookup={r['aid']:r for r in full};source_cases=json.loads((view/'runtime_cases.json').read_text())
    current={};resources={}
    for branch in ('b1','b2'):
        bc=json.loads((root/branch/'config.json').read_text())
        current[branch]=branch_records(root,branch,bc,cases)
        resources[branch]=summarize(root,branch,bc,cases)
        if resources[branch]['failed_or_incomplete'] or not resources[branch]['accounting_complete'] or resources[branch]['unfinished_sessions']:
            raise Failure('incomplete_run','Cannot claim completed comparison; inspect '+str(root/branch))
    r1_root=Path(r1_evaluation or '/scratch/yz705/clh_candidate_a_r1_recovery_7rZvggub/evaluation')
    r1_report=json.loads((r1_root/'evaluation.json').read_text())
    if not r1_report['complete_inference']:raise Failure('comparison_scope','R1 development incomplete')
    r1_rows=json.loads((r1_root/'canonical_evaluation_inputs_private.json').read_text())
    r1={r['aid']:r for r in r1_rows}
    r1_base=Path(r1_report['resources']['base_dir'])
    r1_cases=json.loads((r1_base/'runtime_cases.json').read_text())
    if len(r1)!=len(r1_rows):raise Failure('comparison_scope','R1 contains duplicated note IDs')
    rows=[]
    for aid,case in cases.items():
        prev=lookup[aid]
        if prev['split']!='development' or prev['status']!='ok' or digest(case['notes'])!=digest(source_cases[aid]['notes']) or canon(prev['baseline'])!=case['predicted_codes']:
            raise Failure('comparison_scope','V1 input mismatch')
        if (aid not in r1 or aid not in r1_cases or digest(r1_cases[aid]['notes'])!=digest(case['notes'])
            or any(r1[aid][k]!=case[k] for k in ('hadm_id','subject_id','split'))
            or canon(r1[aid]['gold'])!=canon(prev['gold']) or canon(r1[aid]['baseline'])!=canon(prev['baseline'])):
            raise Failure('comparison_scope','R1 baseline/gold mismatch')
        rows.append({**{k:case[k] for k in ('aid','note_id','hadm_id','subject_id','split')},
            'baseline':canon(prev['baseline']),'validity':canon(prev['validity']),'gold':canon(prev['gold']),
            'v1':canon(prev['refined']),'r1':canon(r1[aid]['refined']),
            'b1':canon(current['b1'][aid]['final_codes']),'b2':canon(current['b2'][aid]['final_codes'])})
    fields=['baseline','validity','v1','r1','b1','b2'];results=[];paired=[];metric_differences=[]
    monitor=clh_metrics_function(project_root) if project_root else None
    for unit,sample in [('note',rows),('admission',group(rows,fields))]:
        for f in fields:
            row={'unit':unit,'variant':f,'units':len(sample),**metrics(sample,f)}
            if monitor:
                row['original_clh_monitor']=monitor(sample,f)
                for key in ('f1_micro','f1_macro','precision','recall'):
                    if not math.isclose(row[key],row['original_clh_monitor'][key],rel_tol=1e-5,abs_tol=1e-6):
                        metric_differences.append({'unit':unit,'variant':f,'metric':key,
                            'exact':row[key],'original_clh':row['original_clh_monitor'][key]})
            results.append(row)
        for old_field,new_field in [('v1','b1'),('b1','b2'),('v1','b2')]:
            paired.append({'unit':unit,'comparison':new_field+'_minus_'+old_field,
                'changes':changes([{**r,'baseline':r[old_field]} for r in sample],new_field),
                'metric_differences':{k:metrics(sample,new_field)[k]-metrics(sample,old_field)[k]
                    for k in ('f1_micro','f1_macro','precision','recall')}})
    shared=json.loads((root/'shared_audit_cost.json').read_text())
    new_total={k:sum(resources[b]['new_api_tokens_all_attempts'][k] for b in ('b1','b2')) for k in ('prompt_tokens','completion_tokens','total_tokens')}
    partial=sum(any(r['hadm_id']==h and r['aid'] not in cases for r in full) for h in {c['hadm_id'] for c in cases.values()})
    report={'method':config['method']+'_separate_evaluation','config_hash':digest(config),'partial_admissions':partial,
        'cohort':config['cohort'],'complete_inference':True,'results':results,'paired_comparisons':paired,
        'resources':resources,'study_new_tokens':new_total,'shared_audit_historical_cost':shared,
        'metric_universe_differences':metric_differences,
        'counting':'Shared audit and B1 Controller are each generated once. B2 attributable totals include shared stages; never sum B1/B2 attributable totals as study expenditure.',
        'scope':'Same evaluated notes; admission union; known FY2022 formatting equally for every method/gold; no sequencing',
        'pilot':not config['settings']['all_notes']}
    path=root/'evaluation'
    if path.exists():
        if json.loads((path/'evaluation.json').read_text())!=report:raise Failure('evaluation_exists','Use a new report directory for changed records')
    else:
        path.mkdir();atomic_json(path/'evaluation.json',report);atomic_json(path/'canonical_inputs_private.json',rows)
        with (path/'metrics.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=['unit','variant','units','TP','FP','FN','f1_micro','f1_macro','precision','recall'],extrasaction='ignore')
            w.writeheader();w.writerows(results)
    print('variant micro-F1 macro-F1 precision recall')
    for row in results:
        if row['unit']=='admission':print(row['variant'],*[f'{row[k]:.4f}' for k in ('f1_micro','f1_macro','precision','recall')])
    print('New tokens:',json.dumps(new_total));print('Metric definition differences:',len(metric_differences));print('Evaluation:',path)
    return 0

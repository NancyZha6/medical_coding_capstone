"""Offline matched full-output validation metrics for seven frozen CLH variants."""
import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import html
import json
import math
import os
from pathlib import Path
import sys

VARIANTS = ('V1','R1','B1','B2','C08','C24','COV8')
IDS = ('aid','note_id','hadm_id','subject_id','split')
MAIN = ('f1_micro','f1_macro','precision','recall')
RULES = {
    'primary': 'Admission full-output micro-F1 and macro-F1; exact unordered code sets.',
    'aggregation': 'Union predictions and gold separately across all evaluated notes in each admission; deduplicate.',
    'normalization': 'Read frozen FY2022 canonical evaluation inputs; no new normalization, filtering or top-k cutoff.',
    'precision_and_recall': 'Micro pooled code-instance precision and recall.',
    'f1_macro': 'Preserve original CLH convention: average per-code F1 over gold-or-predicted labels for that variant; exclude TN-only labels.',
    'macro_recall': 'Unweighted mean per-code sensitivity over the same gold-positive labels for all seven variants within each unit level.',
    'per_code_sensitivity': 'TP/(TP+FN); null if gold support is zero. Conditional on a fixed positive case mix, not directly determined by prevalence.',
    'mean_FP_per_admission': 'Total admission-code false positives divided by all 59 admissions, including admissions with zero FP.',
    'reference_scope': 'FP/FN are relative to available MDACE reference annotations, not independent clinical adjudication.',
    'test_accessed': False,
    'inference_requests': 0,
}


def read(path): return json.loads(path.read_text(encoding='utf-8'))
def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def ratio(a,b): return a/b if b else 0.0


def code_set(value):
    if not isinstance(value,list) or any(not isinstance(c,str) or not c or c!=c.strip() for c in value):
        raise ValueError('Expected a canonical code list with nonempty strings')
    if len(value)!=len(set(value)): raise ValueError('Canonical inputs contain duplicate codes')
    return set(value)


def load_source(directory, filename, required):
    directory=directory.resolve(); report_path=directory/'evaluation.json'; rows_path=directory/filename
    report=read(report_path); rows=read(rows_path)
    if not report.get('complete_inference') or report.get('partial_admissions',0):
        raise ValueError('Source evaluation is incomplete or contains partial admissions: '+str(directory))
    if report.get('split','validation')!='validation': raise ValueError('Validation only')
    if not isinstance(rows,list) or len(rows)!=121: raise ValueError('Expected 121 validation notes')
    index={}; admissions={}; patients=set()
    for row in rows:
        if not all(k in row and isinstance(row[k],str) and row[k] for k in IDS):
            raise ValueError('Missing or non-string identifier fields')
        if row['split']!='validation' or row['aid']!=row['hadm_id']+'_'+row['note_id']:
            raise ValueError('Wrong split or inconsistent note identifiers')
        if row['aid'] in index: raise ValueError('Duplicate note aid')
        if row['hadm_id'] in admissions and admissions[row['hadm_id']]!=row['subject_id']:
            raise ValueError('Admission has conflicting patient IDs')
        admissions[row['hadm_id']]=row['subject_id'];patients.add(row['subject_id'])
        for name in ('gold',*required): code_set(row[name])
        index[row['aid']]=row
    if (len(admissions),len(patients))!=(59,59): raise ValueError('Expected 59 admissions and 59 patients')
    return report,index,{str(report_path):sha(report_path),str(rows_path):sha(rows_path)}


def combine(r1,b,c):
    if set(r1)!=set(b) or set(b)!=set(c): raise ValueError('Note membership differs across sources')
    rows=[]
    for aid in sorted(c):
        x,y,z=r1[aid],b[aid],c[aid]
        if any(x[k]!=y[k] or y[k]!=z[k] for k in IDS): raise ValueError('Identifiers differ: '+aid)
        if code_set(x['gold'])!=code_set(y['gold']) or code_set(y['gold'])!=code_set(z['gold']):
            raise ValueError('Gold labels differ across sources: '+aid)
        if code_set(x['v1_refined'])!=code_set(y['v1']) or code_set(y['v1'])!=code_set(z['V1']):
            raise ValueError('V1 reference differs across sources: '+aid)
        if code_set(y['b1'])!=code_set(z['B1']): raise ValueError('B1 reference differs across sources: '+aid)
        row={k:z[k] for k in IDS}
        row.update(gold=code_set(z['gold']),V1=code_set(z['V1']),R1=code_set(x['refined']),
            B1=code_set(z['B1']),B2=code_set(y['b2']),C08=code_set(z['C08']),
            C24=code_set(z['C24']),COV8=code_set(z['COV8']))
        rows.append(row)
    return rows


def group(rows):
    grouped={}
    for row in rows:
        entry=grouped.setdefault(row['hadm_id'],{'hadm_id':row['hadm_id'],'subject_id':row['subject_id'],
            'gold':set(),**{v:set() for v in VARIANTS}})
        for key in ('gold',*VARIANTS):entry[key].update(row[key])
    return list(grouped.values())


def calculate(rows,unit):
    labels=sorted(set().union(*(r[k] for r in rows for k in ('gold',*VARIANTS))))
    supports=Counter(code for row in rows for code in row['gold'])
    positive_labels=[code for code in labels if supports[code]>0]
    aggregate=[];per_code=[]
    n=len(rows)
    for variant in VARIANTS:
        counts={code:Counter() for code in labels};exact=fp_units=fn_units=error_units=0
        for row in rows:
            pred,gold=row[variant],row['gold'];tp,fp,fn=pred&gold,pred-gold,gold-pred
            exact+=pred==gold;fp_units+=bool(fp);fn_units+=bool(fn);error_units+=bool(fp or fn)
            for key,codes in (('TP',tp),('FP',fp),('FN',fn)):
                for code in codes:counts[code][key]+=1
        for code in labels:
            co=counts[code];tp,fp,fn=(co[k] for k in ('TP','FP','FN'))
            support=supports[code]
            per_code.append({'unit':unit,'variant':variant,'code':code,'gold_support':support,
                'gold_prevalence':support/n,'predicted_positive_count':tp+fp,'TP':tp,'FP':fp,'FN':fn,
                'sensitivity':tp/support if support else None,
                'precision':tp/(tp+fp) if tp+fp else None,
                'f1':ratio(2*tp,2*tp+fp+fn),
                'sensitivity_estimable':bool(support),
                'support_note':'No gold positives; sensitivity not estimable' if not support else
                    ('One positive example; interpret sensitivity cautiously' if support==1 else '')})
        tp,fp,fn=(sum(co[k] for co in counts.values()) for k in ('TP','FP','FN'))
        active=[co for co in counts.values() if sum(co.values())>0]
        entry={'unit':unit,'variant':variant,'units':n,
            'f1_micro':ratio(2*tp,2*tp+fp+fn),
            'f1_macro':sum(ratio(2*co['TP'],2*co['TP']+co['FP']+co['FN']) for co in active)/max(1,len(active)),
            'precision':ratio(tp,tp+fp),'recall':ratio(tp,tp+fn),
            'macro_recall':sum(counts[code]['TP']/supports[code] for code in positive_labels)/max(1,len(positive_labels)),
            'TP':tp,'FP':fp,'FN':fn,'mean_FP_per_unit':fp/n,'mean_FN_per_unit':fn/n,
            'mean_predicted_codes':(tp+fp)/n,'mean_gold_codes':(tp+fn)/n,
            'exact_set_accuracy':exact/n,'prediction_bias_ratio':ratio(tp+fp,tp+fn),
            'units_with_FP':fp_units,'units_with_FN':fn_units,'units_with_any_error':error_units,
            'macro_recall_gold_positive_labels':len(positive_labels),'f1_macro_active_labels':len(active)}
        if unit=='admission':entry['mean_FP_per_admission']=fp/n;entry['mean_FN_per_admission']=fn/n
        aggregate.append(entry)
    return aggregate,per_code


def verify_saved(summaries,report,aliases):
    saved={(r['unit'],r['variant']):r for r in report['results']}
    lookup={(r['unit'],r['variant']):r for r in summaries}
    for variant,alias in aliases.items():
        for unit in ('note','admission'):
            row=lookup[unit,variant];old=saved[unit,alias]
            for key in (*MAIN,'TP','FP','FN'):
                if key not in old or not math.isclose(row[key],old[key],rel_tol=1e-9,abs_tol=1e-10):
                    raise ValueError(f'Recomputed result disagrees with source: {unit}/{variant}/{key}')


def write_csv(path,rows):
    with path.open('w',newline='',encoding='utf-8') as handle:
        writer=csv.DictWriter(handle,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def display_table(rows):
    columns=[('variant','Variant'),('f1_micro','Micro-F1'),('f1_macro','Macro-F1'),('precision','Precision'),
        ('recall','Micro-recall'),('macro_recall','Macro-recall'),('TP','TP'),('FP','FP'),('FN','FN'),
        ('mean_FP_per_admission','FP/admission'),('mean_FN_per_admission','FN/admission')]
    table=['| '+' | '.join(title for _,title in columns)+' |','| '+' | '.join('---' for _ in columns)+' |']
    for row in rows:
        table.append('| '+' | '.join(str(row[k]) if k=='variant' or k in {'TP','FP','FN'} else f'{row[k]:.4f}' for k,_ in columns)+' |')
    return '\n'.join(table),columns


def main():
    os.umask(0o077)
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--r1-evaluation',type=Path,default=Path('/scratch/yz705/clh_candidate_a_r1_validation_VHGmEwCC/evaluation'))
    parser.add_argument('--b-evaluation',type=Path,default=Path('/scratch/yz705/clh_b_compact_workflow_UhYeGdbM/validation/evaluation'))
    parser.add_argument('--c-evaluation',type=Path,default=Path('/scratch/yz705/clh_c_validation_recovery_4nWelOOc/evaluation'))
    parser.add_argument('--output-dir',type=Path,required=True)
    args=parser.parse_args(); output=args.output_dir.resolve()
    sources=[args.r1_evaluation,args.b_evaluation,args.c_evaluation]
    if output.exists() and any(output.iterdir()):raise ValueError('Use a fresh output directory')
    if any(output==s.resolve() or s.resolve() in output.parents or output in s.resolve().parents for s in sources):
        raise ValueError('Output must be outside the original evaluation directories')
    rr,ri,rf=load_source(sources[0],'canonical_evaluation_inputs_private.json',('refined','v1_refined'))
    br,bi,bf=load_source(sources[1],'canonical_inputs_private.json',('v1','b1','b2'))
    cr,ci,cf=load_source(sources[2],'canonical_inputs_private.json',('V1','B1','C08','C24','COV8'))
    if cr.get('final_cov8_counts',{}).get('successful_notes')!=121:
        raise ValueError('Use the final merged COV8 recovery evaluation, not its original fallback evaluation')
    rows=combine(ri,bi,ci); admissions=group(rows)
    note_metrics,note_codes=calculate(rows,'note'); admission_metrics,admission_codes=calculate(admissions,'admission')
    all_metrics=note_metrics+admission_metrics
    verify_saved(all_metrics,rr,{'V1':'v1_refined','R1':'refined'})
    verify_saved(all_metrics,br,{'V1':'v1','B1':'b1','B2':'b2'})
    verify_saved(all_metrics,cr,{'V1':'V1','B1':'B1','C08':'C08','C24':'C24','COV8':'COV8'})
    fingerprints={**rf,**bf,**cf}
    if any(sha(Path(path))!=value for path,value in fingerprints.items()):raise ValueError('A source changed during calculation')
    output.mkdir(parents=True,exist_ok=True)
    write_csv(output/'admission_metrics.csv',admission_metrics);write_csv(output/'note_metrics.csv',note_metrics)
    write_csv(output/'per_code_sensitivity_admission.csv',admission_codes)
    write_csv(output/'per_code_sensitivity_note.csv',note_codes)
    summary={'generated_utc':datetime.now(timezone.utc).isoformat(),'split':'validation',
        'cohort':{'notes':len(rows),'admissions':len(admissions),'patients':len({r['subject_id'] for r in rows})},
        'definitions':RULES,'source_fingerprints':fingerprints,'script_sha256':sha(Path(__file__)),
        'all_original_metrics_verified':True,'admission_metrics':admission_metrics,'note_metrics':note_metrics,
        'new_inference_requests':0,'new_inference_tokens':0}
    (output/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    markdown,columns=display_table(admission_metrics)
    (output/'admission_table.txt').write_text(markdown+'\n')
    table='<table><thead><tr>'+''.join('<th>'+html.escape(title)+'</th>' for _,title in columns)+'</tr></thead><tbody>'
    for row in admission_metrics:
        table+='<tr>'+''.join('<td>'+html.escape(str(row[k]) if k=='variant' or k in {'TP','FP','FN'} else f'{row[k]:.4f}')+'</td>' for k,_ in columns)+'</tr>'
    table+='</tbody></table>'
    details=''.join('<li><b>'+html.escape(k)+':</b> '+html.escape(str(value))+'</li>' for k,value in RULES.items())
    body='<!doctype html><html lang="en"><meta charset="utf-8"><title>CLH seven-variant validation evaluation</title><style>body{font:16px system-ui,sans-serif;line-height:1.55;margin:36px;color:#192a3a}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}th,td{padding:9px 10px;border-bottom:1px solid #d5dee5;text-align:right}th:first-child,td:first-child{text-align:left}th{background:#edf3f7}h1{font-size:26px}li{margin:8px 0}.scroll{overflow-x:auto}</style><h1>CLH seven-variant full-output validation evaluation</h1><p>Matched cohort: 121 evaluated notes, 59 admissions, 59 patients. Primary metrics: admission-level micro-F1 and macro-F1. All original four-metric and TP/FP/FN results matched the frozen source evaluations.</p><div class="scroll">'+table+'</div><p>Per-code sensitivity is available in per_code_sensitivity_admission.csv. Sensitivity with zero gold positives is left blank; rare-code estimates require caution.</p><ul>'+details+'</ul><p>No clinical note text or admission/patient identifiers are exported in these report files. See summary.json for source fingerprints.</p></html>'
    (output/'report.html').write_text(body)
    print('VALIDATION: 121 notes / 59 admissions / 59 patients; all original metrics verified')
    print(markdown);print('Files:',output)
    return 0


if __name__=='__main__':
    try:raise SystemExit(main())
    except (ValueError,KeyError,FileNotFoundError) as exc:
        print('STOP:',str(exc),file=sys.stderr);raise SystemExit(1)

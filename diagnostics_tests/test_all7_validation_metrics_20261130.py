"""Matched cohorts, support-aware sensitivity, and full-output metric preservation."""
from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys
import pytest
import summarize_clh_validation_all7_20261130 as s
from clh_refinement.evaluate import metrics as original_metrics


def test_macro_sensitivity_uses_same_gold_positive_labels_not_prediction_only_codes():
    rows=[]
    for i,gold in enumerate(({'A','B'},{'A'},{'A'})):
        rows.append({'gold':gold,**{v:({'A','X'} if v=='V1' else {'A'}) for v in s.VARIANTS}})
    aggregate,codes=s.calculate(rows,'admission')
    a=aggregate[0]
    assert a['recall']==.75 and a['macro_recall']==.5 and a['FP']==3 and a['mean_FP_per_admission']==1
    assert all(row['macro_recall']==.5 for row in aggregate)
    for variant in s.VARIANTS:
        row=next(r for r in aggregate if r['variant']==variant)
        old=original_metrics(rows,variant)
        assert all(row[k]==old[k] for k in (*s.MAIN,'TP','FP','FN'))
    x=next(row for row in codes if row['variant']=='V1' and row['code']=='X')
    assert x['sensitivity'] is None and not x['sensitivity_estimable']
    b=next(row for row in codes if row['variant']=='V1' and row['code']=='B')
    assert b['gold_support']==1 and b['sensitivity']==0


def test_admission_union_deduplicates_codes_without_truncating():
    many={str(i) for i in range(20)}
    rows=[dict(hadm_id='1',subject_id='2',gold=many,**{v:many for v in s.VARIANTS}) for _ in range(2)]
    merged=s.group(rows)
    assert len(merged)==1 and len(merged[0]['V1'])==20
    result,_=s.calculate(merged,'admission')
    assert result[0]['TP']==20 and result[0]['FP']==0 and result[0]['f1_micro']==1


def sample():
    c=dict(aid='1_2',note_id='2',hadm_id='1',subject_id='3',split='validation',gold=['A'],
           V1=['A'],B1=['A'],C08=['A'],C24=['A'],COV8=['A'])
    b={k:c[k] for k in s.IDS};b.update(gold=['A'],v1=['A'],b1=['A'],b2=['A'])
    r={k:c[k] for k in s.IDS};r.update(gold=['A'],v1_refined=['A'],refined=['A'])
    return {'1_2':r},{'1_2':b},{'1_2':c}


@pytest.mark.parametrize('kind',['gold','patient','v1','b1','membership'])
def test_mismatched_sources_are_rejected(kind):
    r,b,c=sample()
    if kind=='gold':b['1_2']['gold']=['B']
    elif kind=='patient':b['1_2']['subject_id']='4'
    elif kind=='v1':r['1_2']['v1_refined']=[]
    elif kind=='b1':b['1_2']['b1']=[]
    else:r={}
    with pytest.raises(ValueError):s.combine(r,b,c)


def test_mismatched_original_metric_stops_verification():
    row=dict(unit='admission',variant='V1',**{k:1 for k in (*s.MAIN,'TP','FP','FN')})
    note=dict(row,unit='note')
    report={'results':[dict(note,variant='v1'),dict(row,variant='v1',f1_macro=.5)]}
    with pytest.raises(ValueError):s.verify_saved([note,row],report,{'V1':'v1'})


def test_end_to_end_offline_report_on_synthetic_validation(tmp_path):
    complete=[]
    for i in range(121):
        h=str(100000+i%59);n=str(2000+i)
        row=dict(aid=h+'_'+n,note_id=n,hadm_id=h,subject_id=str(3000+i%59),split='validation',gold=['A','B'] if i%3==0 else ['A'])
        for j,v in enumerate(s.VARIANTS):row[v]=['A']+(['B'] if i%4==j%4 else [])+(['X'] if i%7==j else [])
        complete.append(row)
    mappings=[{'V1':'v1_refined','R1':'refined'},{'V1':'v1','B1':'b1','B2':'b2'},
              {v:v for v in ('V1','B1','C08','C24','COV8')}]
    paths=[]
    for i,mapping in enumerate(mappings):
        path=tmp_path/str(i);path.mkdir();paths.append(path)
        raw=[]
        for original in complete:
            row={k:original[k] for k in (*s.IDS,'gold')}
            for variant,alias in mapping.items():row[alias]=original[variant]
            raw.append(row)
        normalized=[{**r,**{k:set(r[k]) for k in ('gold',*s.VARIANTS)}} for r in complete]
        summaries=[]
        for unit,records in [('note',normalized),('admission',s.group(normalized))]:
            for v,alias in mapping.items():summaries.append(dict(unit=unit,variant=alias,**original_metrics(records,v)))
        report=dict(complete_inference=True,split='validation',results=summaries)
        if i==2:report['final_cov8_counts']={'successful_notes':121}
        (path/'evaluation.json').write_text(json.dumps(report))
        filename='canonical_evaluation_inputs_private.json' if i==0 else 'canonical_inputs_private.json'
        (path/filename).write_text(json.dumps(raw))
    output=tmp_path/'report'
    command=[sys.executable,str(Path(s.__file__)),'--r1-evaluation',str(paths[0]),'--b-evaluation',str(paths[1]),
             '--c-evaluation',str(paths[2]),'--output-dir',str(output)]
    result=subprocess.run(command,capture_output=True,text=True)
    assert result.returncode==0,result.stderr
    summary=json.loads((output/'summary.json').read_text())
    assert summary['cohort']==dict(notes=121,admissions=59,patients=59)
    assert summary['all_original_metrics_verified'] and summary['new_inference_requests']==0
    assert len(summary['admission_metrics'])==7
    assert all((output/name).is_file() for name in ['report.html','admission_metrics.csv','note_metrics.csv',
        'per_code_sensitivity_admission.csv','per_code_sensitivity_note.csv','admission_table.txt'])
    assert 'hadm_id' not in (output/'per_code_sensitivity_admission.csv').read_text()
    assert subprocess.run(command,capture_output=True).returncode==1

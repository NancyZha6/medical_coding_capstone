"""Separate gold-aware development evaluator; never imported by runtime agents."""
import argparse
from collections import Counter
from contextlib import ExitStack
import fcntl
import json
import os
from pathlib import Path

import numpy as np
from clh_refinement.data import Failure,atomic_json,digest
from clh_refinement.evaluate import metrics,changes
from clh_refinement_b_20261126.evaluate import group
from clh_refinement_v2a_r1.reference import canonical_codes
from clh_refinement.run import load_record
from gold_error_analysis.report import recorded_usage
from .run import load,read,Retriever,ARMS


TOKEN_KEYS=('prompt_tokens','completion_tokens','total_tokens')
METRICS=('f1_micro','f1_macro','precision','recall')


def ledger(directories,aids,allowed_stages=None):
    seen={};stages={};seconds=Counter();unknown=[];attempts=0
    for directory in directories:
        for path in sorted((directory/'attempts').glob('*.json')):
            row=read(path)
            if not row.get('inference_sent') or row.get('aid') not in aids:continue
            if allowed_stages is not None and row['stage'] not in allowed_stages:continue
            key=row.get('attempt_id',str(path));checksum=digest(row)
            if key in seen:
                if seen[key]!=checksum:raise Failure('cost','Conflicting duplicate attempt')
                continue
            seen[key]=checksum;attempts+=1;usage=recorded_usage(row.get('usage'));stage=row['stage']
            if row.get('status') in {'in_flight','transport_error'} or usage is None:
                unknown.append(str(path));continue
            values=stages.setdefault(stage,{k:0 for k in TOKEN_KEYS})
            for k in TOKEN_KEYS:values[k]+=usage[k]
            seconds[stage]+=row.get('elapsed_seconds',0)
    return {'tokens_by_stage':stages,'recorded_request_seconds_by_stage':dict(seconds),
        'recorded_total_tokens':{k:sum(s[k] for s in stages.values()) for k in TOKEN_KEYS},
        'sent_attempts':attempts,'unknown_usage':unknown,'accounting_complete':not unknown}


def paired_bootstrap(rows,repetitions,seed=1):
    if repetitions<1000:raise Failure('bootstrap','Use at least 1000 replicates')
    fields=('B1',*ARMS);patients=sorted({r['subject_id'] for r in rows})
    labels=sorted(set().union(*(set(r[f]) for r in rows for f in (*fields,'gold'))))
    pi={p:i for i,p in enumerate(patients)};li={c:i for i,c in enumerate(labels)}
    counts={f:np.zeros((3,len(patients),len(labels))) for f in fields}
    for r in rows:
        g=set(r['gold'])
        for f in fields:
            p=set(r[f])
            for k,items in enumerate((p&g,p-g,g-p)):
                for c in items:counts[f][k,pi[r['subject_id']],li[c]]+=1
    def compute(c,w):
        tp,fp,fn=(w@x for x in c);t,p,n=(x.sum(axis=1) for x in (tp,fp,fn))
        ratio=lambda a,b:np.divide(a,b,out=np.zeros_like(a),where=b!=0)
        return np.stack((ratio(2*t,2*t+p+n),ratio(ratio(2*tp,2*tp+fp+fn).sum(axis=1),((tp+fp+fn)>0).sum(axis=1)),ratio(t,t+p),ratio(t,t+n)),axis=1)
    rng=np.random.default_rng(seed);draws={f:[] for f in fields}
    for start in range(0,repetitions,200):
        w=rng.multinomial(len(patients),np.full(len(patients),1/len(patients)),size=min(200,repetitions-start)).astype(float)
        for f in fields:draws[f].append(compute(counts[f],w))
    draws={f:np.concatenate(v) for f,v in draws.items()};result={}
    for f,before in [('C08','B1'),('C24','C08'),('C24','B1'),('COV8','B1')]:
        diff=draws[f]-draws[before];point=metrics(rows,f);baseline=metrics(rows,before)
        result[f+'_minus_'+before]={}
        for i,k in enumerate(METRICS):
            lo,hi=np.quantile(diff[:,i],[.025,.975])
            result[f+'_minus_'+before][k]={'difference':point[k]-baseline[k],'ci95_low':float(lo),'ci95_high':float(hi)}
    return {'patients':len(patients),'replicates':repetitions,'seed':seed,'comparisons':result,
        'method':'Exploratory paired patient percentile bootstrap; macro excludes resampled TN-only labels per method; no multiplicity adjustment; development estimates do not establish generalization'}


def _evaluate(root,gold_file,output,repetitions):
    if output.exists():raise Failure('output','Use a fresh evaluation directory')
    reference=Retriever();canon=lambda c:canonical_codes(c,reference.bank)
    config,cases,upstream,_=load(root,'C24')
    other,other_cases,other_upstream,_=load(root,'COV8')
    if cases!=other_cases or upstream!=other_upstream:raise Failure('scope','Arm membership/input mismatch')
    _,control_cases,control_upstream,_=load(root,'C08')
    if cases!=control_cases or upstream!=control_upstream:raise Failure('scope','Matched control input differs')
    report=read(gold_file.parent/'evaluation.json')
    if report['split']!='development' or not report['complete_inference']:
        raise Failure('scope','Gold source must be the complete frozen development evaluation')
    raw=read(gold_file)
    if len(raw)!=355 or any(r['split']!='development' for r in raw) or len({r['aid'] for r in raw})!=355:
        raise Failure('scope','Expected 355 unique development rows')
    lookup={r['aid']:r for r in raw};selected_admissions={c['hadm_id'] for c in cases.values()}
    if any(r['aid'] not in cases for r in raw if r['hadm_id'] in selected_admissions):
        raise Failure('scope','Partial admissions are not permitted')
    rows=[];statuses={a:Counter() for a in ARMS};records={a:{} for a in statuses};configs={}
    for arm in statuses:configs[arm]=read(root/arm/'config.json')
    for aid,case in cases.items():
        old=lookup[aid]
        if any(old[k]!=case[k] for k in ('note_id','hadm_id','subject_id','split')) or canon(upstream[aid]['final_codes'])!=old['b1']:
            raise Failure('scope','B1 or evaluated membership differs')
        row={k:case[k] for k in ('aid','note_id','hadm_id','subject_id','split')}
        row.update(gold=old['gold'],B1=old['b1'],V1=old['v1'])
        for arm in statuses:
            p=root/arm/'records'/f'{aid}.json'
            record=load_record(p,digest(configs[arm]),digest(case)) if p.exists() else None
            if record:records[arm][aid]=record
            status=record['status'] if record else 'not_run';statuses[arm][status]+=1
            row[arm]=canon(record['final_codes']) if record else old['b1']
            if record and status!='ok' and row[arm]!=old['b1']:
                raise Failure('fallback','Failure must retain B1 output')
        if not set(row['B1'])<=set(row['COV8']):raise Failure('add_only','COV8 removed a B1 code')
        rows.append(row)
    aids=set(cases);source=Path(config['source_study']);source_config=read(source/'config.json')
    shared=ledger([Path(p) for p in source_config['audit_ledgers']],aids,{'audit'})
    b1=ledger([source/'b1'],aids)
    reference_cost={k:shared['tokens_by_stage'].get('audit',{}).get(k,0)+b1['recorded_total_tokens'][k] for k in TOKEN_KEYS}
    costs={}
    for arm,cfg in configs.items():
        directories=[root/arm]
        if cfg['pilot_source']:directories.insert(0,Path(cfg['pilot_source'])/arm)
        if cfg.get('pilot_recovery'):directories.insert(1,Path(cfg['pilot_recovery']))
        own=ledger(directories,aids)
        sessions=[read(p) for directory in directories for p in (directory/'sessions').glob('*.json')]
        unfinished=sum('finished_utc' not in s for s in sessions)
        reused={a for a in aids if a not in records[arm] or records[arm][a]['status']!='ok' or records[arm][a].get('decision_reused')}
        base_controller=b1 if arm=='COV8' else ledger([source/'b1'],reused)
        attributable={k:shared['tokens_by_stage'].get('audit',{}).get(k,0)+base_controller['recorded_total_tokens'][k]+own['recorded_total_tokens'][k] for k in TOKEN_KEYS}
        costs[arm]={'new_experiment_including_pilot':own,'attributable_refinement_tokens':attributable,
            'worker_session_seconds_including_pilot':sum(s.get('wall_seconds',0) for s in sessions if s.get('mode','inference')=='inference'),
            'preflight_seconds_including_pilot':sum(s.get('wall_seconds',0) for s in sessions if s.get('mode')=='preflight'),
            'unfinished_sessions':unfinished,
            'difference_from_B1':{k:attributable[k]-reference_cost[k] for k in TOKEN_KEYS},
            'accounting_complete':not unfinished and own['accounting_complete'] and shared['accounting_complete'] and base_controller['accounting_complete'],
            'scope':'Shared Auditor counted once. COV8 also includes frozen B1 Controller. C24 includes historical Controller only for reused/fallback decisions. Do not sum attributable totals as actual study expenditure.'}
    results=[];fields=['V1','B1',*ARMS];admissions=group(rows,fields)
    for unit,sample in [('note',rows),('admission',admissions)]:
        for field in fields:
            results.append({'unit':unit,'variant':field,**metrics(sample,field),
                'paired_changes_vs_B1':changes([{**r,'baseline':r['B1']} for r in sample],field),
                'paired_changes_vs_C08':changes([{**r,'baseline':r['C08']} for r in sample],field)})
    complete=all(sum(v.values())==len(cases) and v['ok']==len(cases) for v in statuses.values())
    fully_attempted=all(not v['not_run'] for v in statuses.values())
    outcome={'cohort':config['cohort'],'notes':len(rows),'admissions':len(admissions),
        'patients':len({r['subject_id'] for r in rows}),'complete_inference':complete,
        'status_counts':{k:dict(v) for k,v in statuses.items()},'fallback_policy':'Every failed/unrun note retains B1; no exclusions',
        'results':results,'costs':costs,'B1_reference_refinement_tokens':reference_cost,
        'matched_depth_comparison':'C24 minus C08: matched input encoding, model and configuration on different physical GPUs; reused pilot C24 came from the C08 API. Cost/timing differences are descriptive, not a controlled hardware comparison.',
        'C24_variant':'Adaptive up-to24, depth24/20/16/12/8 selected by token budget; not fixed top24',
        'C24_effective_depth_counts':dict(Counter(str(r.get('candidate_limit','unknown')) for r in records['C24'].values())),
        'C24_minus_C08_attributable_tokens':{k:costs['C24']['attributable_refinement_tokens'][k]-costs['C08']['attributable_refinement_tokens'][k] for k in TOKEN_KEYS},
        'bootstrap':paired_bootstrap(admissions,repetitions) if fully_attempted else None,
        'preliminary':not complete,'scope':'Same development evaluated notes; admission union; no validation/test; pilot is operational and descriptive',
        'execution_policy':'49 pilot notes reused per arm; two COV8 pilot notes separately recovered. Remaining notes use unchanged initial v2 requests with the pinned general recovery policy. All old failed and recovery attempts included in cost.',
        'source_gold_sha256':__import__('hashlib').sha256(gold_file.read_bytes()).hexdigest()}
    output.mkdir(parents=True);atomic_json(output/'evaluation.json',outcome)
    atomic_json(output/'canonical_inputs_private.json',rows)
    print(json.dumps({k:v for k,v in outcome.items() if k!='bootstrap'},indent=2))
    print('Evaluation:',output)
    return int(not complete or not all(c['accounting_complete'] for c in costs.values()))


def evaluate(root,gold_file,output,repetitions):
    with ExitStack() as stack:
        for arm in ARMS:
            handle=stack.enter_context((root/arm/'.lock').open('a'))
            fcntl.flock(handle,fcntl.LOCK_SH|fcntl.LOCK_NB)
        return _evaluate(root,gold_file,output,repetitions)


if __name__=='__main__':
    os.umask(0o077);p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--study-dir',type=Path,required=True)
    p.add_argument('--gold-input',type=Path,default=Path('/scratch/yz705/clh_b_compact_workflow_UhYeGdbM/development/evaluation/canonical_inputs_private.json'))
    p.add_argument('--output-dir',type=Path,required=True);p.add_argument('--replicates',type=int,default=10000)
    a=p.parse_args();raise SystemExit(evaluate(a.study_dir.resolve(),a.gold_input.resolve(),a.output_dir.resolve(),a.replicates))

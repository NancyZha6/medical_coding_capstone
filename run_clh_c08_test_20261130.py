"""Frozen C08 held-out test: fresh V1 audit, enhanced top8, compact Controller."""
import argparse
from copy import deepcopy
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import uuid

from clh_refinement.data import Failure, atomic_json, digest, prepare as prepare_cases, prediction_projection
from clh_refinement.client import now, usage_summary
from clh_refinement.run import load_record
from clh_refinement.protocol import audit_messages, audit_schema, routed_tools
from clh_refinement_recovery.core import deduplicate_audit
from clh_refinement_v2a_r1.reference import canonical_codes
from clh_refinement_b_20261126.study import BASELINE_HASH, MANIFEST_HASH, INPUTS, release as b_release
from clh_refinement_b_20261126.pipeline import b1
from clh_c_full_20261128_v3 import run as frozen
from clh_c_full_20261128_v3 import pipeline as p
from clh_c_development_20261127_v2.run import sources as pilot_sources
import run_clh_c_validation_20261128 as validation
from summarize_clh_validation_all7_20261130 import calculate

ROOT=Path(__file__).resolve().parent
SCRIPT=Path(__file__).resolve()
METHOD='clh_c08_frozen_test_20261130'
POLICY={'selection':'C08 selected using completed development/validation only; no test-driven selection',
    'runtime':'One evaluated note per input; fresh V1 Auditor, B1 enhanced fixed top8 retrieval, compact JSON Controller; one round',
    'audit_repair':'Deduplicate exact repeated evidence IDs, then apply unchanged V1 validator; unknown IDs rejected; all patches logged',
    'fallback':'After valid audit and nonfatal exhausted C08 Controller, run bounded original B1 Controller as on-demand fallback; keep failure status. Failed audit/fallback retains canonical original CLH. Ambiguous requests stop immediately.',
    'evaluation':'Full unordered sets; note metrics and admission union; no top10, no sequencing',
    'cost':'All actual fresh audit, C08 Controller, B1 fallback and failed requests counted; historical original CLH cost excluded and not imputed'}


def read(path):return json.loads(path.read_text())
def sha(path):
    import hashlib
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def sources():
    files={**b_release()['sources'],**pilot_sources(),**frozen.sources()}
    extra=[SCRIPT,ROOT/'run_clh_c08_test_20261130.sh',ROOT/'run_clh_c_validation_20261128.py',
        ROOT/'recover_clh_c_full_20261128.py',ROOT/'summarize_clh_validation_all7_20261130.py']
    for path in extra:files[str(path.relative_to(ROOT))]=sha(path)
    return files


def check_cases(cases):
    fields={'aid','note_id','hadm_id','subject_id','split','notes','predicted_codes'}
    if (len(cases),len({c['hadm_id'] for c in cases.values()}),len({c['subject_id'] for c in cases.values()}))!=(84,60,59):
        raise Failure('scope','Expected complete test: 84 notes, 60 admissions, 59 patients')
    if any(set(c)!=fields or c['split']!='test' or c['aid']!=a for a,c in cases.items()):
        raise Failure('scope','Test runtime fields only; gold fields forbidden')
    if any(len(c['notes'])!=1 or c['notes'][0]['note_id']!=c['note_id'] or not c['notes'][0]['text'].strip() for c in cases.values()):
        raise Failure('scope','Exactly one matching evaluated note with nonempty text is required')


def prepare(args):
    recovery=read(args.validation_recovery.resolve()/'config.json')
    valroot=Path(recovery['validation'])
    selected,_,_,prompts=validation.load(valroot,'C08')
    settings={**selected['identity']['settings'],'split':'test','all_notes':True,'aids':None,'base_url':args.base_url}
    if not settings['base_url'].startswith('http://127.0.0.1:') or not settings['base_url'].endswith('/v1'):
        raise Failure('endpoint','Explicit loopback API ending in /v1 required')
    for key,path in INPUTS.items():settings[key]=path
    settings['expected_baseline_notes']=560
    if digest(prediction_projection(settings['predictions']))!=BASELINE_HASH or sha(settings['manifest'])!=MANIFEST_HASH:
        raise Failure('source_changed','Baseline predictions or fixed patient manifest changed')
    cases,cohort=prepare_cases(settings);check_cases(cases)
    reference=frozen.Retriever()
    if reference.manifest!=selected['identity']['reference']:raise Failure('reference','FY2022 reference differs from validation')
    prompts={'auditor':(ROOT/'clh_refinement/prompts/auditor.txt').read_text(),'controller':prompts['controller']}
    if prompts['controller']!=(ROOT/'clh_refinement/prompts/controller.txt').read_text():
        raise Failure('prompt_changed','Controller prompt differs from frozen V1')
    output=args.output_dir.resolve()
    if output.exists() and any(output.iterdir()):raise Failure('output','Prepare requires a fresh output directory')
    cfg={'method':METHOD,'settings':settings,'case_hash':digest(cases),'cohort':cohort,'sources':sources(),
        'prompt_hash':digest(prompts),'official_reference':reference.manifest,'policy':POLICY,
        'generation':{'temperature':0,'top_p':1,'seed':1,'enable_thinking':False},'gold_in_runtime':False,
        'validation_config_hash':digest(selected),'validation_config_path':str(valroot/'C08/config.json'),
        'baseline_projection_hash':BASELINE_HASH,'manifest_sha256':MANIFEST_HASH}
    for folder in ('records','attempts','stages','sessions','audit_normalizations'):(output/folder).mkdir(parents=True,exist_ok=True)
    atomic_json(output/'config.json',cfg);atomic_json(output/'runtime_cases.json',cases);atomic_json(output/'prompts.json',prompts)
    print(json.dumps({'study':str(output),'cohort':cohort,'new_inference_requests':0,'fresh_audit':True,'policy':POLICY},indent=2))


def load(output):
    cfg=read(output/'config.json');cases=read(output/'runtime_cases.json');prompts=read(output/'prompts.json')
    check_cases(cases)
    if cfg['method']!=METHOD or cfg['sources']!=sources() or cfg['case_hash']!=digest(cases) or cfg['prompt_hash']!=digest(prompts):
        raise Failure('source_changed','Frozen test source/input changed')
    if digest(read(Path(cfg['validation_config_path'])))!=cfg['validation_config_hash']:
        raise Failure('source_changed','Selected validation configuration changed')
    return cfg,cases,prompts


class StageClient:
    def __init__(self,client):self.client=client
    def call(self,aid,stage,messages,schema,validator):
        return self.client.call(aid,'fallback_b1_controller' if stage=='controller' else stage,messages,schema,validator)


def refine(case,reference,client,prompts,output):
    raw_work={**case,'predicted_codes':reference.valid_only(case['predicted_codes'])}
    def validate(content):
        audit,patches=deduplicate_audit(content,raw_work)
        if patches:atomic_json(output/'audit_normalizations'/(case['aid']+'_'+digest(content)+'.json'),
            {'patches':patches,'policy':'Exact repeated IDs only; original strict V1 audit validator passed'})
        return audit
    audit=client.call(case['aid'],'audit',lambda feedback:audit_messages(raw_work,reference,prompts['auditor'],feedback),
        audit_schema(raw_work),validate)
    canon=lambda codes:canonical_codes(codes,reference.bank)
    normalized=deepcopy(audit);coverage={}
    for code,value in normalized['coverage'].items():
        key=canon([code])[0]
        if key in coverage:raise Failure('audit','Ambiguous code aliases in coverage')
        coverage[key]=value
    normalized['coverage']=coverage
    for issue in normalized['issues']:issue['affected_codes']=canon(issue['affected_codes'])
    canonical_case={**case,'predicted_codes':canon(case['predicted_codes'])}
    work={**canonical_case,'predicted_codes':reference.valid_only(canonical_case['predicted_codes'])}
    normalized,_=deduplicate_audit(json.dumps(normalized),work)
    validity_changes=[{'issue_type':'E07','action':'delete','old_codes':[c],'new_codes':[],
        'applied':True,'reason':'Pinned FY2022 complete-code policy'} for c in canonical_case['predicted_codes'] if c not in work['predicted_codes']]
    upstream={'audit':normalized,'tools':routed_tools(work,normalized,reference,8),'changes':validity_changes}
    upstream['record_hash']=digest(upstream)
    try:result=p.c08(canonical_case,upstream,reference,client,prompts['controller'])
    except Failure as exc:
        if exc.kind!='attempts_exhausted':raise
        fallback=b1(canonical_case,normalized,reference,StageClient(client),prompts['controller'])
        result={**fallback,'status':'fallback_after_failure','error_kind':exc.kind,'error':str(exc),
                'fallback_to_B1':True,'c08_controller_failed':True}
    result.update(fresh_audit=True,audit=normalized)
    return result


def status(output):
    cfg,cases,_=load(output);records=[]
    for aid,case in cases.items():
        path=output/'records'/(aid+'.json')
        if path.exists():records.append(load_record(path,digest(cfg),digest(case)))
    sessions=[read(p) for p in (output/'sessions').glob('*.json')]
    result={'notes':84,'admissions':60,'patients':59,'successful_notes':sum(r['status']=='ok' for r in records),
        'failed_notes':sum(r['status']!='ok' for r in records),'not_run':84-len(records),
        'inference_session_seconds':sum(s.get('wall_seconds',0) for s in sessions if s['mode']=='inference'),
        'unfinished_sessions':sum('finished_utc' not in s for s in sessions),**usage_summary(output)}
    atomic_json(output/'summary.json',result);return result


def run(output,preflight=False):
    with (output/'.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        cfg,cases,prompts=load(output);reference=frozen.Retriever()
        client=frozen.Client(output,cfg['settings'],digest(cfg));start=time.monotonic()
        session={'started_utc':now(),'mode':'preflight' if preflight else 'inference'}
        path=output/'sessions'/(uuid.uuid4().hex+'.json');atomic_json(path,session);stopped=None;plans=[]
        try:
            client.connect()
            for aid,case in cases.items():
                target=output/'records'/(aid+'.json')
                if target.exists():load_record(target,digest(cfg),digest(case));continue
                if preflight:
                    work={**case,'predicted_codes':reference.valid_only(case['predicted_codes'])}
                    plans.append({'aid':aid,**client.plan(audit_messages(work,reference,prompts['auditor']),cfg['settings']['initial_output_tokens'])});continue
                try:row=refine(case,reference,client,prompts,output)
                except Failure as exc:
                    row={'status':'fallback_after_failure','error_kind':exc.kind,'error':str(exc),
                        'final_codes':canonical_codes(case['predicted_codes'],reference.bank),'changes':[],
                        'fallback_to_original_CLH':True}
                    if exc.kind in frozen.FATAL:stopped=exc.kind
                frozen.save(output,cfg,case,row)
                print(json.dumps({'aid':aid,'status':row['status'],'error_kind':row.get('error_kind'),
                    'applied_changes':sum(c.get('applied',False) for c in row.get('changes',[]))}),flush=True)
                if stopped:break
        except (Exception,KeyboardInterrupt) as exc:
            stopped=getattr(exc,'kind',type(exc).__name__);session['error']=str(exc)
            print(json.dumps({'stopped':stopped,'error':str(exc)}),flush=True)
        finally:
            client.close();session.update(finished_utc=now(),wall_seconds=time.monotonic()-start,stopped=stopped);atomic_json(path,session)
        if preflight:
            atomic_json(output/'preflight.json',{'config_hash':digest(cfg),'plans':plans,'stopped':stopped,'new_inference_requests':0})
            print(json.dumps({'checked_notes':len(plans),'stopped':stopped}));return int(stopped is not None)
        result=status(output);print(json.dumps(result,indent=2));return int(stopped is not None or result['not_run'] or result['failed_notes'] or not result['accounting_complete'])


def evaluate(output):
    from clh_refinement_b_20261126.evaluate import group
    from clh_refinement.evaluate import changes
    with (output/'.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_SH|fcntl.LOCK_NB)
        cfg,cases,_=load(output);summary=status(output)
        if summary['not_run'] or summary['unfinished_sessions'] or not summary['accounting_complete']:
            raise Failure('incomplete','All test notes and API usage must be accounted for before evaluation')
        reference=frozen.Retriever();canon=lambda codes:canonical_codes(codes,reference.bank)
        if digest(prediction_projection(cfg['settings']['predictions']))!=BASELINE_HASH or sha(cfg['settings']['manifest'])!=MANIFEST_HASH:
            raise Failure('source_changed','Fixed baseline/manifest changed')
        # Gold enters only this explicit post-inference evaluation command.
        raw=read(Path(cfg['settings']['predictions']));selected={str(r['aid']):r for r in raw if str(r['aid']) in cases}
        if set(selected)!=set(cases):raise Failure('scope','Gold membership differs')
        rows=[]
        for aid,case in cases.items():
            record=load_record(output/'records'/(aid+'.json'),digest(cfg),digest(case))
            rows.append({**{k:case[k] for k in ('aid','note_id','hadm_id','subject_id','split')},
                'gold':set(canon(selected[aid]['targets'])),'CLH':set(canon(case['predicted_codes'])),
                'C08':set(canon(record['final_codes']))})
        # Reuse the frozen definitions with an explicit local variant list.
        import summarize_clh_validation_all7_20261130 as scoring
        previous=scoring.VARIANTS
        try:
            scoring.VARIANTS=('CLH','C08')
            note,code_note=scoring.calculate(rows,'note')
            admissions=group(rows,['CLH','C08']);adm,code_adm=scoring.calculate(admissions,'admission')
        finally:scoring.VARIANTS=previous
        report={'method':METHOD,'split':'test','notes':84,'admissions':60,'patients':59,
            'complete_inference':summary['successful_notes']==84,'results':note+adm,'runtime':summary,
            'policy':POLICY,'gold_in_runtime':False,'config_hash':digest(cfg),
            'paired_changes':changes([{**r,'baseline':r['CLH']} for r in admissions],'C08'),
            'paired_patient_bootstrap':bootstrap(admissions),
            'cost_scope':'Measured fresh refinement only, including all audit/Controller/fallback/failed attempts; original CLH cost unknown here and excluded'}
        dest=output/'evaluation'
        if dest.exists():
            if read(dest/'evaluation.json')!=report:raise Failure('output','Existing evaluation differs; inspect source')
        else:
            dest.mkdir();atomic_json(dest/'evaluation.json',report)
            scoring.write_csv(dest/'admission_metrics.csv',adm);scoring.write_csv(dest/'note_metrics.csv',note)
            scoring.write_csv(dest/'per_code_sensitivity_admission.csv',code_adm);scoring.write_csv(dest/'per_code_sensitivity_note.csv',code_note)
        print('FINAL TEST admission metrics: variant micro-F1 macro-F1 precision recall macro-recall FP FN FP/admission')
        for row in adm:print(row['variant'],*[f'{row[k]:.6f}' for k in ('f1_micro','f1_macro','precision','recall','macro_recall')],row['FP'],row['FN'],f"{row['mean_FP_per_admission']:.4f}")
        print('Evaluation:',dest);return int(not report['complete_inference'])


def bootstrap(rows,repetitions=10000):
    import numpy as np
    patients=sorted({r['subject_id'] for r in rows})
    labels=sorted(set().union(*(r[k] for r in rows for k in ('CLH','C08','gold'))))
    pi={p:i for i,p in enumerate(patients)};li={c:i for i,c in enumerate(labels)}
    counts={v:np.zeros((3,len(patients),len(labels))) for v in ('CLH','C08')}
    gold=np.zeros((len(patients),len(labels)))
    for row in rows:
        for c in row['gold']:gold[pi[row['subject_id']],li[c]]+=1
        for v in counts:
            for k,codes in enumerate((row[v]&row['gold'],row[v]-row['gold'],row['gold']-row[v])):
                for c in codes:counts[v][k,pi[row['subject_id']],li[c]]+=1
    def divide(a,b):return np.divide(a,b,out=np.zeros_like(a),where=b!=0)
    def compute(v,w):
        tp,fp,fn=(w@x for x in counts[v]);t,p,n=(x.sum(axis=1) for x in (tp,fp,fn));support=w@gold
        return np.stack((divide(2*t,2*t+p+n),divide(divide(2*tp,2*tp+fp+fn).sum(axis=1),((tp+fp+fn)>0).sum(axis=1)),
            divide(t,t+p),divide(t,t+n),divide(divide(tp,support).sum(axis=1),(support>0).sum(axis=1))),axis=1)
    rng=np.random.default_rng(1);draws=[]
    for start in range(0,repetitions,200):
        w=rng.multinomial(len(patients),np.full(len(patients),1/len(patients)),size=min(200,repetitions-start)).astype(float)
        draws.append(compute('C08',w)-compute('CLH',w))
    diffs=np.concatenate(draws);point=compute('C08',np.ones((1,len(patients))))-compute('CLH',np.ones((1,len(patients))))
    names=('f1_micro','f1_macro','precision','recall','macro_recall')
    return {'patients':len(patients),'replicates':repetitions,'seed':1,
        'method':'Paired patient percentile bootstrap; all admissions of a sampled patient retained together; macro metrics exclude resampled zero-support/active labels according to their frozen definitions; nominal 95% intervals, no multiplicity correction',
        'C08_minus_CLH':{k:{'difference':float(point[0,i]),'ci95_low':float(np.quantile(diffs[:,i],.025)),
            'ci95_high':float(np.quantile(diffs[:,i],.975))} for i,k in enumerate(names)}}


def main():
    os.umask(0o077);parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=['prepare','preflight','run','status','evaluate','execute'])
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--base-url',default='http://127.0.0.1:6546/v1')
    parser.add_argument('--validation-recovery',type=Path,default=Path('/scratch/yz705/clh_c_validation_recovery_4nWelOOc'))
    args=parser.parse_args();output=args.output_dir.resolve()
    if args.command=='prepare':prepare(args);return 0
    if args.command=='status':print(json.dumps(status(output),indent=2));return 0
    if args.command=='evaluate':return evaluate(output)
    if args.command=='execute':
        code=run(output)
        return code if code else evaluate(output)
    return run(output,args.command=='preflight')


if __name__=='__main__':raise SystemExit(main())

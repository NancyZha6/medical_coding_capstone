"""Recover failed development notes; retain successes and report interrupted costs."""
import argparse
import fcntl
import json
from pathlib import Path
import time
import uuid

import clh_b2_recovery_20261126 as old
from clh_refinement.data import Failure,atomic_json,digest
from clh_refinement.client import now,usage_summary
from clh_refinement.run import load_record
from clh_refinement_b_20261126.retrieval import Retriever
from clh_refinement_b_20261126.study import PROJECT
from .common import CompactClient,release
from .evaluation import evaluate


def prepare(study,previous,output,extra):
    frozen=release()
    source,cases,b1,original=old.setup(study,previous)
    status=usage_summary(previous)
    unfinished=sum('finished_utc' not in old.read(p) for p in (previous/'sessions').glob('*.json'))
    if not status['accounting_complete'] or unfinished:
        raise Failure('source_accounting','First recovery is unfinished or has unknown usage')
    combined=old.combined_records(previous,source,cases,original)
    if len(combined)!=len(cases) or any(r['status']!='ok' and r.get('error_kind')!='truncated' for r in combined.values()):
        raise Failure('recovery_scope','Expected complete first-recovery coverage with only truncation failures')
    selected=[a for a in cases if combined[a]['status']!='ok']
    snapshots={str(study/p):h for p,h in old.fingerprint(study).items()}
    for directory in [previous]+extra:
        for name in ('config.json',):
            if (directory/name).exists():snapshots[str(directory/name)]=old.sha(directory/name)
        for name in ('records','stages','sessions','attempts'):
            for p in (directory/name).glob('*.json'):snapshots[str(p)]=old.sha(p)
    config={'method':'clh_b2_compact_development_recovery_20261127','sources':frozen,
        'study':str(study),'previous':str(previous),'cost_only_runs':[str(p) for p in extra],
        'fingerprints':snapshots,'eligible_aids':selected,'input_hashes':{a:digest(c) for a,c in cases.items()},
        'preserved_successes':len(cases)-len(selected),'settings':source['settings'],
        'server_requirement':{'backend':'xgrammar','disable_any_whitespace':True},'gold_in_runtime':False}
    path=output/'config.json'
    if path.exists():
        if old.read(path)!=config:raise Failure('configuration_changed','Recovery inputs or source versions changed')
    else:atomic_json(path,config)
    for name in ('records','stages','sessions','attempts'):(output/name).mkdir(exist_ok=True)
    return config,cases,b1,combined


def records(output,config,cases,original):
    merged={a:r for a,r in original.items() if r['status']=='ok'}
    for aid in config['eligible_aids']:
        path=output/'records'/f'{aid}.json'
        if path.exists():merged[aid]=load_record(path,digest(config),digest(cases[aid]))
    return merged


def summarize(output,config,cases,original):
    merged=records(output,config,cases,original)
    paths=[Path(config['study'])/'b2',Path(config['previous'])]+[Path(p) for p in config['cost_only_runs']]+[output]
    ledgers={str(p):usage_summary(p) for p in paths}
    total={k:sum(u['recorded_api_tokens_all_attempts'][k] for u in ledgers.values())
        for k in ('prompt_tokens','completion_tokens','total_tokens')}
    sessions=[old.read(p) for directory in paths for p in (directory/'sessions').glob('*.json')]
    b1usage=usage_summary(Path(config['study'])/'b1')['recorded_api_tokens_all_attempts']
    historical=old.read(Path(config['study'])/'shared_audit_cost.json')['tokens_all_original_audit_attempts']
    result={'completed_notes':sum(r['status']=='ok' for r in merged.values()),
        'failed_or_incomplete':len(cases)-sum(r['status']=='ok' for r in merged.values()),
        'preserved_successes':config['preserved_successes'],'cost_ledgers':ledgers,
        'all_cost_accounting_complete':all(v['accounting_complete'] for v in ledgers.values()),
        'new_recovery_usage':ledgers[str(output)],'b2_recorded_tokens_all_rounds':total,
        'actual_new_development_recorded_tokens':{k:total[k]+b1usage[k] for k in total},
        'b2_attributable_recorded_tokens':{k:total[k]+b1usage[k]+historical[k] for k in total},
        'b2_recorded_worker_seconds_all_rounds':sum(s.get('wall_seconds',0) for s in sessions),
        'unfinished_current_sessions':sum('finished_utc' not in old.read(p) for p in (output/'sessions').glob('*.json')),
        'cost_scope':'Recorded totals are lower bounds when interrupted requests lack API usage. Unknown usage is not zero. Includes all supplied earlier failed attempts; excludes pilot and baseline CLH. Worker times exclude gaps and overlap with B1.',
        'mixed_execution_policy':True,'gold_in_runtime':False}
    atomic_json(output/'summary.json',result)
    atomic_json(output/'predictions.json',[{**{k:c[k] for k in ('aid','note_id','hadm_id','subject_id','split')},
        'output':merged[a]['final_codes'] if a in merged else c['predicted_codes'],
        'status':merged[a]['status'] if a in merged else 'not_run'} for a,c in cases.items()])
    return result,merged


def run(study,previous,output,extra):
    config,cases,b1,original=prepare(study,previous,output,extra)
    merged=records(output,config,cases,original)
    if any(r['status']!='ok' for r in merged.values()):raise Failure('inspect_failure','Inspect saved failures before any further recovery')
    if len(merged)<len(cases):
        ref=Retriever();client=CompactClient(output,config['settings'],digest(config))
        session={'started_utc':now()};path=output/'sessions'/f'{uuid.uuid4().hex}.json'
        atomic_json(path,session);started=time.monotonic()
        try:
            client.connect()
            for aid in config['eligible_aids']:
                if aid in merged:continue
                try:row=old.recover_note(cases[aid],b1[aid],ref,client,True)
                except Failure as exc:
                    if exc.kind in {'ambiguous_request','invalid_checkpoint','http_error','transport_error'}:raise
                    row={'status':'fallback_after_failure','error_kind':exc.kind,'error':str(exc),
                        'final_codes':cases[aid]['predicted_codes'],'changes':[]}
                row.update(aid=aid,config_hash=digest(config),input_hash=digest(cases[aid]))
                row['record_hash']=digest(row);atomic_json(output/'records'/f'{aid}.json',row)
                print(json.dumps({'aid':aid,'status':row['status'],'error_kind':row.get('error_kind')}),flush=True)
                summarize(output,config,cases,original)
        except (Exception,KeyboardInterrupt) as exc:
            session['error']=str(exc);session['stopped']=getattr(exc,'kind',type(exc).__name__)
            print(json.dumps({'stopped':session['stopped'],'error':str(exc)}),flush=True)
        finally:
            client.close();session.update(finished_utc=now(),wall_seconds=time.monotonic()-started)
            atomic_json(path,session)
    result,merged=summarize(output,config,cases,original)
    print(json.dumps(result,indent=2),flush=True)
    if result['failed_or_incomplete'] or not result['new_recovery_usage']['accounting_complete'] or result['unfinished_current_sessions']:
        return 1
    original_config=old.read(study/'config.json')
    evaluate(cases,b1,merged,Path(original_config['audit_view']),result,output/'evaluation',PROJECT)
    return 0


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--study-dir',type=Path,required=True);p.add_argument('--previous-recovery',type=Path,required=True)
    p.add_argument('--output-dir',type=Path,required=True);p.add_argument('--cost-only-runs',nargs='*',type=Path,default=[])
    a=p.parse_args();study=a.study_dir.resolve();previous=a.previous_recovery.resolve();output=a.output_dir.resolve()
    extra=[p.resolve() for p in a.cost_only_runs]
    if len(set([study/'b2',previous,*extra,output]))!=len(extra)+3:
        raise Failure('output_location','All round directories must be distinct')
    if any(output==r or r in output.parents for r in [study,previous,*extra]):
        raise Failure('output_location','Recovery must be outside prior results')
    output.mkdir(parents=True,exist_ok=True)
    handles=[]
    try:
        for path,kind in [(output/'.lock',fcntl.LOCK_EX),(study/'b1/.lock',fcntl.LOCK_SH),
            (study/'b2/.lock',fcntl.LOCK_SH),(previous/'.lock',fcntl.LOCK_SH)]+[(r/'.lock',fcntl.LOCK_SH) for r in extra]:
            handle=path.open('a');handles.append(handle);fcntl.flock(handle,kind|fcntl.LOCK_NB)
        return run(study,previous,output,extra)
    finally:
        for h in handles:h.close()


if __name__=='__main__':raise SystemExit(main())

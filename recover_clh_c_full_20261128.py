"""Separate conservative recovery of COV8 full-development validation failures."""
import argparse
from copy import deepcopy
from contextlib import ExitStack
import fcntl
import hashlib
import json
import os
from pathlib import Path
import time
import uuid

from clh_refinement.data import Failure,atomic_json,digest
from clh_refinement.client import now,usage_summary
from clh_refinement.run import load_record
from gold_error_analysis.report import choice_content
from clh_c_full_20261128_v3.run import load,read,Client,Retriever,save,ARMS
from clh_c_full_20261128_v3 import recovery as base


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def normalize_triage(content,concepts,codes):
    row=base.p.Triage.model_validate_json(content).model_dump();lookup={c['concept_id']:c for c in concepts}
    if set(row['coverage'])!=set(lookup):raise Failure('coverage_error','Missing/extra coverage entries require inspection')
    changes=[]
    for cid,entry in row['coverage'].items():
        inconsistent=((entry['disposition']=='covered')!=bool(entry['covered_codes'])
                      or not set(entry['covered_codes'])<=set(codes))
        if inconsistent:
            changes.append({'concept_id':cid,'old_coverage':deepcopy(entry),'action':'defer_inconsistent_coverage'})
            row['coverage'][cid]={'disposition':'defer','covered_codes':[],
                'reason':'Conservative recovery: inconsistent coverage fields; no clinical coverage or missing diagnosis asserted.'}
    priorities=[]
    for cid in row['priority_ids']:
        c=lookup.get(cid)
        eligible=(c is not None and row['coverage'][cid]['disposition']=='uncovered'
                  and c['claim_state'] in base.p.ELIGIBLE and c['experiencer']=='patient')
        if eligible and cid not in priorities:priorities.append(cid)
        else:changes.append({'concept_id':cid,'action':'remove_ineligible_or_duplicate_priority'})
    row['priority_ids']=priorities
    validated=base.p.validate_triage(json.dumps(row),concepts,codes)
    return validated,changes


class Adapter(base.Adapter):
    def __init__(self,original,new,source_config,case,provenance,upstream):
        super().__init__(original,new,source_config,case,provenance);self.upstream=upstream

    def call(self,aid,stage,messages,schema,validator):
        cache=self.original.output/'stages'/f'{aid}_{stage}.json'
        if cache.exists():return super().call(aid,stage,messages,schema,validator)
        if stage!='triage':raise Failure('stage','Expected an existing validated discovery cache')
        payload=json.loads(messages('')[1]['content']);concepts=payload['discovered_concepts']
        eligible=[]
        for path in (self.original.output/'attempts').glob(aid+'_triage_*.json'):
            attempt=read(path)
            if attempt.get('status') not in {'claim_state','coverage_error'}:continue
            if attempt.get('config_hash')!=digest(self.source_config) or attempt.get('schema_hash')!=digest(schema):
                raise Failure('source','Saved triage fingerprint differs')
            result,changes=normalize_triage(choice_content(attempt['raw_response']),concepts,self.upstream['final_codes'])
            eligible.append((attempt['retry_index'],attempt.get('started_utc',''),path,result,changes))
        if not eligible:raise Failure('triage_recovery','No complete eligible saved triage response')
        _,_,path,result,changes=max(eligible,key=lambda r:(r[0],r[1]))
        self.provenance.append({'stage':'triage','source':'conservative_saved_response_normalization',
            'source_attempt':str(path),'source_sha256':sha(path),'transformations':changes})
        return validator(json.dumps(result))


class GuardedClient:
    def __init__(self,client):self.client=client
    def call(self,aid,stage,messages,schema,validator):
        schema=deepcopy(schema)
        refs=None
        if stage.startswith('recovery_addition_'):
            payload=json.loads(messages('')[1]['content']);issues=payload['audit']['issues']
            if len(issues)!=1:raise Failure('scope','Recovery addition must contain exactly one concept')
            refs=issues[0]['evidence_refs']
            schema['$defs']['Decision']['properties']['evidence_refs']['items']={'type':'string','enum':refs}
        def validate(content):
            if refs is not None and any(not set(d['evidence_refs'])<=set(refs) for d in json.loads(content)['decisions'].values()):
                raise Failure('evidence_error','Recovery may cite only the discovered concept evidence')
            return validator(content)
        return self.client.call(aid,stage,messages,schema,validate)


def setup(full,output):
    cfg,cases,upstream,prompts=load(full,'COV8');selected=[];snapshots={}
    if cfg['cohort']!='full' or len(cases)!=355:raise Failure('scope','Expected full development')
    for name in ('runtime_cases.json','upstream_B1.json','prompts.json'):snapshots[str(full/name)]=sha(full/name)
    for arm in ARMS:
        ac,acases,_,_=load(full,arm)
        if acases!=cases:raise Failure('scope','Arm membership differs')
        folder=full/arm
        if not usage_summary(folder)['accounting_complete'] or any('finished_utc' not in read(p) for p in (folder/'sessions').glob('*.json')):
            raise Failure('accounting','Original worker has unfinished/unconfirmed requests')
        for path in [folder/'config.json',*list((folder/'records').glob('*.json'))]:snapshots[str(path)]=sha(path)
        for aid,case in cases.items():
            row=load_record(folder/'records'/f'{aid}.json',digest(ac),digest(case))
            if row['status']!='ok':
                if arm!='COV8' or row.get('error_kind')!='attempts_exhausted':raise Failure('scope','Unexpected original failure')
                selected.append(aid)
        if arm=='COV8':
            for path in [*list((folder/'attempts').glob('*.json')),*list((folder/'stages').glob('*.json'))]:snapshots[str(path)]=sha(path)
    if len(selected)!=8:raise Failure('scope','Expected exactly eight original COV8 failures')
    recovery={'method':'clh_c_full_conservative_recovery_20261128','full':str(full),'source_config_hash':digest(cfg),
        'script_sha256':sha(Path(__file__)),'selected_aids':selected,'source_fingerprints':snapshots,
        'settings':cfg['identity']['settings'],'gold_in_runtime':False,
        'policy':'Conservatively defer contradictory saved triage entries, remove ineligible priorities without adding priorities; preserve valid source caches; singleton additions constrain citation IDs to the discovered concept and reasons to 400 characters; bounded 4096/8192 output, two attempts per new stage.'}
    path=output/'config.json'
    if path.exists() and read(path)!=recovery:raise Failure('source_changed','Recovery source/configuration changed')
    if not path.exists() and any(p.name!='.lock' for p in output.iterdir()):raise Failure('output','Use fresh output')
    atomic_json(path,recovery)
    for name in ('records','attempts','stages','sessions'):(output/name).mkdir(exist_ok=True)
    return recovery,cfg,cases,upstream,prompts


def run(full,output):
    output.mkdir(parents=True,exist_ok=True)
    with ExitStack() as stack:
        for path,mode in [(output/'.lock',fcntl.LOCK_EX)]+[(full/a/'.lock',fcntl.LOCK_SH) for a in ARMS]:
            h=stack.enter_context(path.open('a'));fcntl.flock(h,mode|fcntl.LOCK_NB)
        config,source,cases,upstream,prompts=setup(full,output)
        original=Client(full/'COV8',source['identity']['settings'],digest(source))
        client=Client(output,config['settings'],digest(config));reference=Retriever()
        session={'started_utc':now()};path=output/'sessions'/f'{uuid.uuid4().hex}.json';started=time.monotonic();atomic_json(path,session)
        try:
            client.connect()
            for aid in config['selected_aids']:
                target=output/'records'/f'{aid}.json'
                if target.exists():
                    record=load_record(target,digest(config),digest(cases[aid]))
                    if record['status']=='ok':continue
                    raise Failure('inspect_failure','A saved recovery failure requires inspection')
                provenance=[];adapter=Adapter(original,GuardedClient(client),source,cases[aid],provenance,upstream[aid])
                try:record=base.recover_note(cases[aid],upstream[aid],adapter,reference,prompts)
                except Failure as exc:
                    record={'status':'fallback_after_failure','error_kind':exc.kind,'error':str(exc),'final_codes':upstream[aid]['final_codes'],'changes':[]}
                record['recovery_provenance']=provenance;save(output,config,cases[aid],record)
                print(json.dumps({'aid':aid,'status':record['status'],'error_kind':record.get('error_kind'),
                    'conservative_triage_transformations':sum(len(p.get('transformations',[])) for p in provenance)}),flush=True)
                if record['status']!='ok':break
        except (Exception,KeyboardInterrupt) as exc:
            session.update(stopped=getattr(exc,'kind',type(exc).__name__),error=str(exc))
            print(json.dumps({'stopped':session['stopped'],'error':str(exc)}),flush=True)
        finally:
            client.close();original.close();session.update(finished_utc=now(),wall_seconds=time.monotonic()-started);atomic_json(path,session)
        records=[load_record(output/'records'/f'{a}.json',digest(config),digest(cases[a])) for a in config['selected_aids'] if (output/'records'/f'{a}.json').exists()]
        result={'recovered_notes':sum(r['status']=='ok' for r in records),'failed_or_incomplete':8-sum(r['status']=='ok' for r in records),
            'preserved_original_successes':347,**usage_summary(output)}
        atomic_json(output/'summary.json',result);print(json.dumps(result,indent=2))
        return int(result['failed_or_incomplete'] or not result['accounting_complete'])


def evaluate(output,destination):
    from clh_c_full_20261128_v3 import evaluate as ev
    if destination.exists():raise Failure('output','Use a fresh evaluation directory')
    cfg=read(output/'config.json');full=Path(cfg['full'])
    if cfg['script_sha256']!=sha(Path(__file__)):raise Failure('source_changed','Recovery script changed')
    for path,h in cfg['source_fingerprints'].items():
        if sha(Path(path))!=h:raise Failure('source_changed','Original run changed')
    source,cases,_,_=load(full,'COV8')
    original_report=output/'original_fallback_evaluation'
    if not original_report.exists():ev.evaluate(full,Path('/scratch/yz705/clh_b_compact_workflow_UhYeGdbM/development/evaluation/canonical_inputs_private.json'),original_report,10000)
    report=read(original_report/'evaluation.json');rows=read(original_report/'canonical_inputs_private.json')
    if len(rows)!=355 or {r['aid'] for r in rows}!=set(cases):raise Failure('scope','Evaluation membership differs')
    for row in rows:
        if row['aid'] in cfg['selected_aids']:
            r=load_record(output/'records'/f'{row["aid"]}.json',digest(cfg),digest(cases[row['aid']]))
            if r['status']!='ok':raise Failure('incomplete','Recovery is incomplete')
            row['COV8']=r['final_codes']
    directories=[full/'COV8',Path(source['pilot_source'])/'COV8',output]
    if source.get('pilot_recovery'):directories.append(Path(source['pilot_recovery']))
    usage=ev.ledger(directories,set(cases))
    if not usage['accounting_complete']:raise Failure('accounting','Usage is incomplete')
    original_counts=deepcopy(report['status_counts']);results=[];fields=['V1','B1',*ARMS];admissions=ev.group(rows,fields)
    for unit,sample in [('note',rows),('admission',admissions)]:
        for field in fields:
            results.append({'unit':unit,'variant':field,**ev.metrics(sample,field),
                'paired_changes_vs_B1':ev.changes([{**r,'baseline':r['B1']} for r in sample],field)})
    cov=report['costs']['COV8'];cov['new_experiment_including_pilot']=usage;baseline=report['B1_reference_refinement_tokens']
    cov['attributable_refinement_tokens']={k:baseline[k]+usage['recorded_total_tokens'][k] for k in ev.TOKEN_KEYS}
    cov['difference_from_B1']=usage['recorded_total_tokens']
    cov['worker_session_seconds_including_pilot']+=sum(read(p).get('wall_seconds',0) for p in (output/'sessions').glob('*.json'))
    report.update(results=results,complete_inference=True,preliminary=False,bootstrap=ev.paired_bootstrap(admissions,10000),
        original_status_counts=original_counts,recovery_config_hash=digest(cfg),
        execution_policy='347 original successful COV8 notes plus eight conservatively recovered notes. Inconsistent saved triage fields are deferred, not upgraded to affirmed. Addition evidence requirements unchanged; original failed attempts and all recoveries counted.')
    recovered=[read(output/'records'/f'{a}.json') for a in cfg['selected_aids']]
    report['conservative_triage_normalization_notes']=sum(any(p.get('source')=='conservative_saved_response_normalization' for p in r.get('recovery_provenance',[])) for r in recovered)
    report['recovered_notes_with_no_priorities']=sum(not r.get('triage',{}).get('priority_ids',[]) for r in recovered)
    report['status_counts']['COV8']={'ok':355}
    destination.mkdir(parents=True);atomic_json(destination/'evaluation.json',report);atomic_json(destination/'canonical_inputs_private.json',rows)
    print('Admission metrics: variant micro-F1 macro-F1 precision recall')
    for r in results:
        if r['unit']=='admission':print(r['variant'],*[f'{r[k]:.5f}' for k in ('f1_micro','f1_macro','precision','recall')])
    print('Evaluation:',destination)


if __name__=='__main__':
    os.umask(0o077);parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--full-dir',type=Path);parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--evaluate',type=Path)
    args=parser.parse_args()
    if args.evaluate:
        with (args.output_dir/'.lock').open('a') as h:
            fcntl.flock(h,fcntl.LOCK_SH|fcntl.LOCK_NB);evaluate(args.output_dir.resolve(),args.evaluate.resolve())
    else:
        if not args.full_dir:parser.error('--full-dir is required for recovery')
        raise SystemExit(run(args.full_dir.resolve(),args.output_dir.resolve()))

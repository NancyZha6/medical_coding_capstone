"""Separate, auditable COV8 pilot recovery. Never edit original runs or stages."""
import argparse
from copy import deepcopy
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
from clh_c_development_20261127_v2 import pipeline as p
from clh_c_development_20261127_v2.run import load,read,Client,Retriever,save


def normalized_discovery(content,case):
    parsed=p.Discovery.model_validate_json(content).model_dump()
    unique=[];seen={};mapping=[]
    for concept in parsed['concepts']:
        # Validate each item with the original source/state validator first.
        p.validate_discovery(json.dumps({'concepts':[concept],'scan_summary':parsed['scan_summary']}),case)
        item={k:v for k,v in concept.items() if k!='concept_id'};key=digest(item)
        if key not in seen:
            seen[key]='C'+str(len(unique)+1)
            unique.append({'concept_id':seen[key],**item})
        mapping.append({'old_id':concept['concept_id'],'new_id':seen[key]})
    return {'concepts':unique,'scan_summary':parsed['scan_summary']},{
        'mapping':mapping,'exact_duplicates_removed':len(parsed['concepts'])-len(unique),
        'policy':'Reindex IDs; remove only objects identical in every other field. Preserve differing evidence, assertion, experiencer, reason and temporal state even if labels match.'}


def salvage(folder,config,case):
    candidates=[]
    for path in (folder/'attempts').glob(case['aid']+'_discovery_*.json'):
        row=read(path)
        if row.get('status')!='discovery_duplicates':continue
        if row.get('config_hash')!=digest(config) or row.get('aid')!=case['aid'] or row.get('schema_hash')!=digest(p.discovery_schema(case)):
            raise Failure('source','Discovery attempt fingerprint differs')
        normalized,transform=normalized_discovery(choice_content(row['raw_response']),case)
        candidates.append((row['retry_index'],row.get('started_utc',''),path,normalized,transform))
    if not candidates:raise Failure('salvage','No eligible complete duplicate-discovery response')
    _,_,path,normalized,transform=max(candidates,key=lambda x:(x[0],x[1]))
    return normalized,{**transform,'source_attempt':str(path),'source_attempt_sha256':sha(path)}


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


class Adapter:
    def __init__(self,original,new,source_config,case,provenance):
        self.original,self.new,self.source_config,self.case,self.provenance=original,new,source_config,case,provenance

    def call(self,aid,stage,messages,schema,validator):
        cache=self.original.output/'stages'/f'{aid}_{stage}.json'
        if cache.exists():
            self.provenance.append({'stage':stage,'source':'validated_original_cache'})
            return self.original.call(aid,stage,messages,schema,validator)
        if stage=='discovery':
            result,transform=salvage(self.original.output,self.source_config,self.case)
            self.provenance.append({'stage':stage,'source':'normalized_saved_response',**transform})
            return result
        if stage!='triage':raise Failure('stage','Only discovery or triage may use this adapter')
        return self.new.call(aid,'recovery_triage',messages,schema,validator)


def recover_note(case,upstream,adapter,reference,prompts):
    # Discovery and triage reuse validated stages; only missing addition work
    # is generated with the explicitly recorded singleton recovery policy.
    original=upstream['final_codes'];work={**case,'predicted_codes':original}
    discovery=adapter.call(case['aid'],'discovery',lambda f:p.discovery_messages(case,prompts['discovery'],f),
        p.discovery_schema(case),lambda content:p.validate_discovery(content,case))
    concepts=discovery['concepts']
    if not concepts:return {'status':'ok','final_codes':original,'changes':[],'discovery':discovery,'triage':{'coverage':{},'priority_ids':[]}}
    def triage_messages(feedback):
        _,text=p.catalogue(case)
        payload={'clinical_note_with_evidence_ids':text,'discovered_concepts':concepts,'existing_codes':reference.checks(original)}
        if feedback:payload['validation_feedback']=feedback
        return [{'role':'system','content':prompts['triage']},{'role':'user','content':json.dumps(payload)}]
    triage=adapter.call(case['aid'],'triage',triage_messages,p.triage_schema(concepts,original),
        lambda content:p.validate_triage(content,concepts,original))
    result={'status':'ok','discovery':discovery,'triage':triage,'final_codes':list(original),'changes':[],'batches':[]}
    lookup={c['concept_id']:c for c in concepts}
    for offset in range(0,len(triage['priority_ids']),4):
        selected=[lookup[cid] for cid in triage['priority_ids'][offset:offset+4]]
        groups=[selected] if (adapter.original.output/'stages'/f'{case["aid"]}_addition_{offset//4}.json').exists() else [[c] for c in selected]
        for j,group in enumerate(groups):
            work={**work,'predicted_codes':result['final_codes']}
            issues=[dict(issue_id='I'+c['concept_id'][1:],issue_type='E01',affected_codes=[],clinical_concept=c['label'],
                evidence_refs=c['evidence_refs'],reason=c['reason'],recommended_action='retrieve_codes',certainty='clear') for c in group]
            audit={'coverage':{c:dict(status='uncertain',evidence_refs=[],reason='Frozen B1 code retained; not re-audited') for c in work['predicted_codes']},
                'text_review_summary':'Independent discovery, add-only pass','issues':issues}
            tools=p.routed_tools(work,audit,reference,8)
            cached=len(groups)==1 and len(group)==len(selected) and (adapter.original.output/'stages'/f'{case["aid"]}_addition_{offset//4}.json').exists()
            client=adapter.original if cached else ShortClient(adapter.new)
            stage=f'addition_{offset//4}' if cached else f'recovery_addition_{offset//4}_{j}'
            response=p.controller(work,audit,tools,reference,client,prompts['addition'],stage,True)
            result['batches'].append({'audit':audit,'tools':tools,**response,'reused_original_stage':cached})
            result['final_codes']=response['final_codes'];result['changes']+=response['changes']
    if not set(original)<=set(result['final_codes']):raise Failure('add_only','B1 code removed')
    result['capped_concept_ids']=[cid for cid,c in triage['coverage'].items() if c['disposition']=='uncovered' and cid not in triage['priority_ids']]
    return result


class ShortClient:
    def __init__(self,client):self.client=client
    def call(self,aid,stage,messages,schema,validator):
        schema=deepcopy(schema);schema['$defs']['Decision']['properties']['reason']['maxLength']=400
        def make(feedback):
            result=messages(feedback);result[0]['content']+='\nEach decision reason must be at most 400 characters. No repeated discussion.'
            return result
        def validate(content):
            if any(len(d['reason'])>400 for d in json.loads(content)['decisions'].values()):
                raise Failure('response_schema','Decision reason exceeds 400 characters')
            return validator(content)
        return self.client.call(aid,stage,make,schema,validate)


def setup(pilot,output):
    config,cases,upstream,prompts=load(pilot,'COV8')
    if config['cohort']!='pilot' or len(cases)!=49:raise Failure('scope','Expected the frozen 49-note v2 pilot')
    snapshots={}
    for name in ('runtime_cases.json','upstream_B1.json','prompts.json'):snapshots[str(pilot/name)]=sha(pilot/name)
    selected=[]
    for arm in ('C08','C24','COV8'):
        ac,acases,_,_=load(pilot,arm)
        if acases!=cases:raise Failure('scope','Arm membership differs')
        folder=pilot/arm
        if not usage_summary(folder)['accounting_complete'] or any('finished_utc' not in read(p) for p in (folder/'sessions').glob('*.json')):
            raise Failure('accounting','Original pilot has unresolved requests/sessions')
        for path in [folder/'config.json',*list((folder/'records').glob('*.json')),*list((folder/'attempts').glob('*.json')),*list((folder/'stages').glob('*.json'))]:snapshots[str(path)]=sha(path)
        for aid,case in cases.items():
            record=load_record(folder/'records'/f'{aid}.json',digest(ac),digest(case))
            if record['status']!='ok':
                if arm!='COV8' or record.get('error_kind') not in {'attempts_exhausted','truncated'}:
                    raise Failure('scope','Unexpected source failure')
                selected.append(aid)
    if len(selected)!=2:raise Failure('scope','Expected exactly two COV8 failures')
    recovery={'method':'clh_c_pilot_recovery_20261128','pilot':str(pilot),'source_config_hash':digest(config),
        'script_sha256':sha(Path(__file__)),'selected_aids':selected,'source_fingerprints':snapshots,
        'settings':config['identity']['settings'],'policy':'Saved duplicate discovery normalization; original successful stages reused; missing additions split to one concept with reason<=400; 4096->8192 only on length, maximum two new attempts per stage','gold_in_runtime':False}
    path=output/'config.json'
    if path.exists() and read(path)!=recovery:raise Failure('source_changed','Recovery configuration changed')
    if not path.exists() and any(p.name!='.lock' for p in output.iterdir()):raise Failure('output','Use a fresh recovery directory')
    atomic_json(path,recovery)
    for name in ('records','attempts','stages','sessions'):(output/name).mkdir(exist_ok=True)
    return recovery,config,cases,upstream,prompts


def run(pilot,output):
    output.mkdir(parents=True,exist_ok=True)
    with (output/'.lock').open('a') as handle:
        fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        held=[]
        try:
            for arm in ('C08','C24','COV8'):
                h=(pilot/arm/'.lock').open('a');fcntl.flock(h,fcntl.LOCK_SH|fcntl.LOCK_NB);held.append(h)
            config,source,cases,upstream,prompts=setup(pilot,output)
            original=Client(pilot/'COV8',source['identity']['settings'],digest(source))
            client=Client(output,config['settings'],digest(config));reference=Retriever()
            session={'started_utc':now()};path=output/'sessions'/f'{uuid.uuid4().hex}.json';started=time.monotonic()
            atomic_json(path,session)
            try:
                client.connect()
                for aid in config['selected_aids']:
                    saved=output/'records'/f'{aid}.json'
                    if saved.exists():
                        record=load_record(saved,digest(config),digest(cases[aid]))
                        if record['status']=='ok':continue
                        raise Failure('inspect_failure','A saved recovery failure requires inspection')
                    provenance=[];adapter=Adapter(original,client,source,cases[aid],provenance)
                    try:record=recover_note(cases[aid],upstream[aid],adapter,reference,prompts)
                    except Failure as exc:
                        record={'status':'fallback_after_failure','error_kind':exc.kind,'error':str(exc),
                            'final_codes':upstream[aid]['final_codes'],'changes':[]}
                    record['recovery_provenance']=provenance;save(output,config,cases[aid],record)
                    print(json.dumps({'aid':aid,'status':record['status'],'error_kind':record.get('error_kind')}),flush=True)
                    if record['status']!='ok':break
            except (Exception,KeyboardInterrupt) as exc:
                session['stopped']=getattr(exc,'kind',type(exc).__name__);session['error']=str(exc)
                print(json.dumps({'stopped':session['stopped'],'error':str(exc)}),flush=True)
            finally:
                client.close();original.close();session.update(finished_utc=now(),wall_seconds=time.monotonic()-started)
                atomic_json(path,session)
            records=[load_record(output/'records'/f'{aid}.json',digest(config),digest(cases[aid])) for aid in config['selected_aids'] if (output/'records'/f'{aid}.json').exists()]
            result={'recovered_notes':sum(r['status']=='ok' for r in records),'failed_or_incomplete':2-sum(r['status']=='ok' for r in records),
                'preserved_original_successes':47,**usage_summary(output)}
            atomic_json(output/'summary.json',result);print(json.dumps(result,indent=2))
            return int(result['failed_or_incomplete'] or not result['accounting_complete'])
        finally:
            for h in held:h.close()


def evaluate(output,destination):
    # Gold-bearing evaluation is a separate explicit command after recovery.
    from clh_c_development_20261127_v2.evaluate import ledger,paired_bootstrap,metrics,changes,group,TOKEN_KEYS
    if destination.exists():raise Failure('output','Use a fresh evaluation directory')
    cfg=read(output/'config.json');pilot=Path(cfg['pilot'])
    if cfg['script_sha256']!=sha(Path(__file__)):raise Failure('source_changed','Recovery script changed')
    for path,h in cfg['source_fingerprints'].items():
        if sha(Path(path))!=h:raise Failure('source_changed','Original pilot changed')
    _,cases,_,_=load(pilot,'COV8');rows=read(pilot/'evaluation/canonical_inputs_private.json')
    if len(rows)!=49 or {r['aid'] for r in rows}!=set(cases):raise Failure('scope','Evaluation membership differs')
    for row in rows:
        if row['aid'] in cfg['selected_aids']:
            r=load_record(output/'records'/f'{row["aid"]}.json',digest(cfg),digest(cases[row['aid']]))
            if r['status']!='ok':raise Failure('incomplete','Recovery is not complete')
            row['COV8']=r['final_codes']
    old=read(pilot/'evaluation/evaluation.json');report=deepcopy(old);results=[]
    fields=['V1','B1','C08','C24','COV8'];admissions=group(rows,fields)
    for unit,sample in [('note',rows),('admission',admissions)]:
        for field in fields:
            results.append({'unit':unit,'variant':field,**metrics(sample,field),
                'paired_changes_vs_B1':changes([{**r,'baseline':r['B1']} for r in sample],field)})
    usage=ledger([pilot/'COV8',output],set(cases))
    if not usage['accounting_complete']:raise Failure('accounting','Usage is incomplete')
    own=report['costs']['COV8'];own['new_experiment_including_pilot']=usage
    baseline=report['B1_reference_refinement_tokens']
    own['attributable_refinement_tokens']={k:baseline[k]+usage['recorded_total_tokens'][k] for k in TOKEN_KEYS}
    own['difference_from_B1']=usage['recorded_total_tokens']
    own['worker_session_seconds_including_pilot']+=sum(read(p).get('wall_seconds',0) for p in (output/'sessions').glob('*.json'))
    report.update(results=results,complete_inference=True,preliminary=False,
        bootstrap=paired_bootstrap(admissions,10000),execution_policy='Mixed: 47 original COV8 successes plus 2 separately recovered notes; no original files modified',
        recovery_config_hash=digest(cfg),original_pilot=str(pilot))
    report['status_counts']['COV8']={'ok':49}
    destination.mkdir(parents=True);atomic_json(destination/'evaluation.json',report)
    atomic_json(destination/'canonical_inputs_private.json',rows)
    print('Admission metrics: variant micro-F1 macro-F1 precision recall')
    for r in results:
        if r['unit']=='admission':print(r['variant'],*[f'{r[k]:.5f}' for k in ('f1_micro','f1_macro','precision','recall')])
    print('Evaluation:',destination)


if __name__=='__main__':
    os.umask(0o077);parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pilot-dir',type=Path,default=Path('/scratch/yz705/clh_c_v2_pilot_koglbf1J'))
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--evaluate',type=Path,help='Write separate combined evaluation instead of running inference')
    args=parser.parse_args()
    if args.evaluate:evaluate(args.output_dir.resolve(),args.evaluate.resolve())
    else:raise SystemExit(run(args.pilot_dir.resolve(),args.output_dir.resolve()))

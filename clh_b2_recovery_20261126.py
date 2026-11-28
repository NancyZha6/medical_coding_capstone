"""Bounded B2 recovery; preserve original B1 and successful B2 records."""
import argparse
from copy import deepcopy
import csv
import fcntl
import hashlib
import json
import math
from pathlib import Path
import time
import uuid

from clh_refinement.data import Failure, atomic_json, digest
from clh_refinement.client import ModelClient, now, usage_summary
from clh_refinement.run import load_record
from clh_refinement_b_20261126 import evidence
from clh_refinement_b_20261126.study import load_study, branch_records, PROJECT
from clh_refinement_b_20261126.retrieval import Retriever

METHOD = 'clh_b2_bounded_length_recovery_20261126'


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fingerprint(study):
    paths = [study/'config.json', study/'runtime_cases.json']
    for branch in ('b1', 'b2'):
        paths.append(study/branch/'config.json')
        for directory in ('records', 'attempts', 'sessions', 'stages'):
            paths.extend((study/branch/directory).glob('*.json'))
    return {str(p.relative_to(study)): sha(p) for p in sorted(paths)}


class RecoveryClient(ModelClient):
    def call(self, aid, stage, make_messages, schema, validator):
        cache = self.output/'stages'/f'{aid}_{stage}.json'
        previous = [read(p) for p in (self.output/'attempts').glob(f'{aid}_{stage}_*.json')] if not cache.exists() else []
        if any(p['status'] in {'in_flight', 'transport_error', 'ok'} for p in previous):
            raise Failure('ambiguous_request', 'Inspect an unconfirmed request or missing successful stage pointer')
        old = self.settings
        if any(p['status']=='truncated' and (p.get('max_tokens',0)>=old['max_output_tokens']
            or p.get('max_tokens',0)>=p.get('actual_server_context',10**9)-p.get('prompt_tokens_preflight',0)-64)
            for p in previous):
            raise Failure('truncated', 'Saved batch already reached its maximum feasible budget; split without re-generation')
        desired = 32768 if any(p['status']=='truncated' for p in previous) else old['initial_output_tokens']
        remaining = 2-len(previous)
        if previous and remaining<=0:
            if all(p['status']=='truncated' for p in previous):
                raise Failure('truncated', 'Recorded length-limited batch exhausted; split without repeating it')
            raise Failure('attempts_exhausted', 'Recorded non-length failures require inspection')
        self.settings = {**old, 'initial_output_tokens':desired, 'max_attempts':max(1, remaining)}
        try:
            return super().call(aid, stage, make_messages, schema, validator)
        finally:
            self.settings = old


def audit_batches(case, edits, reference, client, initial=16384, node='root'):
    units, contexts, schema = evidence.context_and_schema(case, edits, reference)
    old = client.settings
    client.settings = {**old, 'initial_output_tokens':initial}
    try:
        return client.call(case['aid'], 'evidence_'+node,
            lambda _: evidence.messages(case, edits, units, contexts), schema,
            lambda content: evidence.validate(content, edits, units, contexts, schema))
    except Failure as exc:
        if exc.kind!='truncated' or len(edits)<=1:
            raise
        items = list(edits.items()); midpoint = len(items)//2
        left = audit_batches(case, dict(items[:midpoint]), reference, client, 16384, node+'L')
        right = audit_batches(case, dict(items[midpoint:]), reference, client, 16384, node+'R')
        return {**left, **right}
    finally:
        client.settings = old


def recover_note(case, upstream, reference, client, previously_truncated):
    applied = {c['issue_id'] for c in upstream['changes'] if c.get('issue_id') and c.get('applied')}
    edits = {i:d for i,d in upstream['decisions'].items() if i in applied}
    work = {**case, 'predicted_codes':upstream['validity_codes']}
    checks = audit_batches(work, edits, reference, client, 32768 if previously_truncated else 16384) if edits else {}
    if edits:
        final, trace = evidence.commit(work, upstream['audit'], upstream['tools'], upstream['decisions'], checks, reference)
        changes = [c for c in upstream['changes'] if not c.get('issue_id')]+trace
    else:
        final, changes = upstream['final_codes'], upstream['changes']
    return {'status':'ok', 'final_codes':final, 'changes':changes, 'b2_checks':checks,
        'upstream_b1_record_hash':upstream['record_hash'], 'execution_policy':METHOD,
        'previously_truncated':previously_truncated, 'evidence_requested':bool(edits)}


def originals(study):
    config, cases, _, _ = load_study(study)
    if not config['settings']['all_notes'] or len(cases)!=355:
        raise Failure('cohort', 'Expected the full frozen development study')
    b1 = branch_records(study, 'b1', read(study/'b1/config.json'), cases)
    b2 = branch_records(study, 'b2', read(study/'b2/config.json'), cases)
    if len(b1)!=len(cases) or any(r['status']!='ok' for r in b1.values()):
        raise Failure('upstream', 'B1 must already be complete')
    for branch in ('b1', 'b2'):
        if not usage_summary(study/branch)['accounting_complete']:
            raise Failure('accounting', 'Original unconfirmed API usage requires inspection')
        if any('finished_utc' not in read(p) for p in (study/branch/'sessions').glob('*.json')):
            raise Failure('unfinished_session', 'Original worker session is unfinished')
    if any(r['status']!='ok' and r.get('error_kind')!='truncated' for r in b2.values()):
        raise Failure('recovery_scope', 'Only known truncation failures and unprocessed notes are eligible')
    return config, cases, b1, b2


def setup(study, output):
    source, cases, b1, b2 = originals(study)
    selected = ([a for a in cases if a in b2 and b2[a]['status']!='ok']
        + [a for a in cases if a not in b2])
    config = {'method':METHOD, 'study':str(study), 'original_config_hash':digest(source),
        'source_fingerprints':fingerprint(study), 'code_sha256':sha(Path(__file__)),
        'eligible_aids':selected, 'preserved_successes':len(cases)-len(selected),
        'settings':{**source['settings'], 'base_url':source['endpoints']['b2'],
            'initial_output_tokens':16384, 'max_output_tokens':32768, 'max_attempts':2},
        'policy':'Same prompt/schema/evidence rules; 16k then 32k only on length; known old truncations start at 32k; binary issue splitting only after length exhaustion; single-issue exhaustion remains an explicit failure',
        'gold_in_runtime':False, 'mixed_execution_policy':True}
    path = output/'config.json'
    if path.exists():
        if read(path)!=config:
            raise Failure('configuration_changed', 'Recovery source, code or policy changed')
    else:
        if any((output/n).exists() for n in ('records','attempts','stages','sessions')):
            raise Failure('configuration_changed', 'Orphan recovery data without configuration')
        atomic_json(path, config)
    for name in ('records','attempts','stages','sessions'):
        (output/name).mkdir(exist_ok=True)
    return config, cases, b1, b2


def combined_records(output, config, cases, original):
    result = {a:r for a,r in original.items() if r['status']=='ok'}
    for aid in config['eligible_aids']:
        path = output/'records'/f'{aid}.json'
        if path.exists():
            result[aid] = load_record(path, digest(config), digest(cases[aid]))
    return result


def summary(study, output, config, cases, original):
    records = combined_records(output, config, cases, original)
    usage = usage_summary(output)
    old_b2 = usage_summary(study/'b2')['recorded_api_tokens_all_attempts']
    old_b1 = usage_summary(study/'b1')['recorded_api_tokens_all_attempts']
    fresh = usage['recorded_api_tokens_all_attempts']
    historical = read(study/'shared_audit_cost.json')['tokens_all_original_audit_attempts']
    sessions = [read(p) for p in (output/'sessions').glob('*.json')]
    old_sessions = [read(p) for p in (study/'b2/sessions').glob('*.json')]
    data = {'method':METHOD, 'study':str(study), 'preserved_successes':config['preserved_successes'],
        'completed_notes':sum(r['status']=='ok' for r in records.values()),
        'failed_or_incomplete':len(cases)-sum(r['status']=='ok' for r in records.values()),
        **usage, 'recovery_api_tokens':fresh,
        'b2_original_plus_recovery_tokens':{k:old_b2[k]+fresh[k] for k in fresh},
        'development_study_new_tokens':{k:old_b1[k]+old_b2[k]+fresh[k] for k in fresh},
        'b2_attributable_tokens':{k:historical[k]+old_b1[k]+old_b2[k]+fresh[k] for k in fresh},
        'recovery_worker_seconds':sum(s.get('wall_seconds',0) for s in sessions),
        'b2_original_plus_recovery_worker_seconds':sum(s.get('wall_seconds',0) for s in old_sessions+sessions),
        'unfinished_recovery_sessions':sum('finished_utc' not in s for s in sessions),
        'scope':'Includes original failed B2 attempts. New development expenditure counts shared B1 once; excludes pilot and historical Auditor. Worker times overlap with B1 and are not full-study wall time.',
        'mixed_execution_policy':True, 'gold_in_runtime':False}
    atomic_json(output/'summary.json', data)
    atomic_json(output/'predictions.json', [{**{k:c[k] for k in ('aid','note_id','hadm_id','subject_id','split')},
        'output':records[a]['final_codes'] if a in records else c['predicted_codes'],
        'status':records[a]['status'] if a in records else 'not_run',
        'source':'original_b2' if a not in config['eligible_aids'] else 'recovery'} for a,c in cases.items()])
    return data


def run(study, output):
    config, cases, upstream, original = setup(study, output)
    existing = combined_records(output, config, cases, original)
    if any(r['status']!='ok' for r in existing.values()):
        raise Failure('inspect_failure', 'Recovery failures require inspection; do not duplicate them')
    if len(existing)==len(cases):
        print(json.dumps(summary(study,output,config,cases,original),indent=2));return 0
    reference = Retriever(); client = RecoveryClient(output,config['settings'],digest(config))
    session = {'started_utc':now()}; path = output/'sessions'/f'{uuid.uuid4().hex}.json'
    atomic_json(path,session); started=time.monotonic(); stopped=None; failures=0
    try:
        client.connect()
        for aid in config['eligible_aids']:
            if aid in existing:
                continue
            case=cases[aid]
            try:
                row=recover_note(case,upstream[aid],reference,client,aid in original)
            except Failure as exc:
                if exc.kind in {'ambiguous_request','invalid_checkpoint'}:
                    raise
                row={'status':'fallback_after_failure','error_kind':exc.kind,'error':str(exc),
                    'final_codes':case['predicted_codes'],'changes':[]}
                failures+=1
                if exc.kind in {'transport_error','http_error','model_error','context_configuration'} or failures>=3:
                    stopped=exc.kind
            row.update(aid=aid,config_hash=digest(config),input_hash=digest(case))
            row['record_hash']=digest(row);atomic_json(output/'records'/f'{aid}.json',row)
            print(json.dumps({'aid':aid,'status':row['status'],'error_kind':row.get('error_kind')}),flush=True)
            summary(study,output,config,cases,original)
            if stopped:
                break
    except (Exception,KeyboardInterrupt) as exc:
        stopped=getattr(exc,'kind',type(exc).__name__);session['error']=str(exc)
        print(json.dumps({'stopped':stopped,'error':str(exc)}),flush=True)
    finally:
        client.close();session.update(finished_utc=now(),wall_seconds=time.monotonic()-started,stopped=stopped)
        atomic_json(path,session)
        report=summary(study,output,config,cases,original)
    print(json.dumps(report,indent=2),flush=True)
    return int(bool(stopped or report['failed_or_incomplete'] or not report['accounting_complete']))


def evaluate(study, output):
    from clh_refinement.evaluate import load_evaluation, metrics, changes, clh_metrics_function
    from clh_refinement_b_20261126.evaluate import group
    from clh_refinement_v2a_r1.reference import canonical_codes
    config,cases,b1,b2=setup(study,output);data=summary(study,output,config,cases,b2)
    if data['failed_or_incomplete'] or not data['accounting_complete'] or data['unfinished_recovery_sessions']:
        raise Failure('incomplete_run','Recovery is not complete')
    records=combined_records(output,config,cases,b2);source=read(study/'config.json')
    view=Path(source['audit_view']);old=read(view/'config.json')
    previous,_,_=load_evaluation(view,Path(old['settings']['predictions']),Path(old['settings']['manifest']))
    lookup={r['aid']:r for r in previous};old_cases=read(view/'runtime_cases.json')
    reference=Retriever();canon=lambda c:canonical_codes(c,reference.bank)
    rows=[]
    for aid,case in cases.items():
        prev=lookup[aid]
        if (prev['status']!='ok' or digest(old_cases[aid]['notes'])!=digest(case['notes'])
            or canon(prev['baseline'])!=case['predicted_codes']
            or any(prev[k]!=case[k] for k in ('hadm_id','subject_id','split'))):
            raise Failure('comparison_scope','V1 source differs')
        rows.append({**{k:case[k] for k in ('aid','note_id','hadm_id','subject_id','split')},
            'gold':canon(prev['gold']),'baseline':canon(prev['baseline']),'validity':canon(prev['validity']),
            'v1':canon(prev['refined']),'b1':canon(b1[aid]['final_codes']),
            'b2_recovered':canon(records[aid]['final_codes'])})
    fields=['baseline','validity','v1','b1','b2_recovered'];results=[];paired=[];differences=[]
    monitor=clh_metrics_function(PROJECT)
    for unit,sample in [('note',rows),('admission',group(rows,fields))]:
        for field in fields:
            result={'unit':unit,'variant':field,'units':len(sample),**metrics(sample,field)}
            result['original_clh_monitor']=monitor(sample,field)
            for k in ('f1_micro','f1_macro','precision','recall'):
                if not math.isclose(result[k],result['original_clh_monitor'][k],rel_tol=1e-5,abs_tol=1e-6):
                    differences.append({'unit':unit,'variant':field,'metric':k,'exact':result[k],
                        'original_clh':result['original_clh_monitor'][k]})
            results.append(result)
        for old_field,new_field in [('v1','b1'),('b1','b2_recovered'),('v1','b2_recovered')]:
            paired.append({'unit':unit,'comparison':new_field+'_minus_'+old_field,
                'changes':changes([{**r,'baseline':r[old_field]} for r in sample],new_field)})
    report={'method':METHOD,'complete_inference':True,'config_hash':digest(config),'resources':data,
        'results':results,'paired_comparisons':paired,'metric_universe_differences':differences,
        'scope':'Same development notes; admission union; original successes plus explicit recovery execution policy; no gold in inference'}
    folder=output/'evaluation';folder.mkdir(exist_ok=True)
    atomic_json(folder/'evaluation.json',report);atomic_json(folder/'canonical_inputs_private.json',rows)
    with (folder/'metrics.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=['unit','variant','units','TP','FP','FN','f1_micro','f1_macro','precision','recall'],extrasaction='ignore')
        writer.writeheader();writer.writerows(results)
    for row in results:
        if row['unit']=='admission':
            print(row['variant'],*[f'{row[k]:.4f}' for k in ('f1_micro','f1_macro','precision','recall')])
    print('Evaluation:',folder)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--study-dir',type=Path,required=True)
    p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--evaluate-only',action='store_true')
    a=p.parse_args();study=a.study_dir.resolve();output=a.output_dir.resolve()
    if output==study or study in output.parents:
        raise Failure('output_location','Keep recovery outside the original study')
    output.mkdir(parents=True,exist_ok=True)
    with (output/'.lock').open('a') as lock, (study/'b1/.lock').open('a') as b1lock, (study/'b2/.lock').open('a') as b2lock:
        for handle,kind in ((lock,fcntl.LOCK_EX),(b1lock,fcntl.LOCK_SH),(b2lock,fcntl.LOCK_SH)):
            fcntl.flock(handle,kind|fcntl.LOCK_NB)
        code=0 if a.evaluate_only else run(study,output)
        if not code:
            evaluate(study,output)
        return code


if __name__=='__main__':
    raise SystemExit(main())

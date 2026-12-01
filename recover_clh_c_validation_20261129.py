"""Separate one-note validation discovery recovery, with immutable source and full costs."""
import argparse
from contextlib import ExitStack, redirect_stdout
from copy import deepcopy
import fcntl
import json
import os
from pathlib import Path
import time
import uuid

from clh_refinement.data import Failure, atomic_json, catalogue, digest
from clh_refinement.client import now, usage_summary
from clh_refinement.run import load_record
from gold_error_analysis.report import choice_content
import run_clh_c_validation_20261128 as validation
from clh_c_full_20261128_v3 import run as frozen
from clh_c_full_20261128_v3 import pipeline as p
from clh_c_full_20261128_v3 import evaluate as ev
from clh_c_full_20261128_v3.recovery import recover_note
from recover_clh_c_full_20261128 import GuardedClient, normalize_triage, sha

SCRIPT = Path(__file__).resolve()
POLICY = ('Selected solely by recorded discovery evidence-validation failure. Remove exact duplicate '
          'evidence IDs within each concept, preserving order and all clinical fields; never remove '
          'or map unknown IDs. Validate with the original strict validator. If no saved response '
          'passes, make at most two fresh discovery requests in a separate ledger, same model and '
          'budgets. Continue triage with conservative structural recovery and singleton additions '
          'with the existing source-ID and reason-length constraints. No gold in runtime.')


def normalize_discovery(content, case):
    try: row = p.Discovery.model_validate_json(content).model_dump()
    except ValueError as exc: raise Failure('response_schema', 'Invalid discovery JSON') from exc
    source, _ = catalogue(case)
    changes = []
    for concept in row['concepts']:
        refs = concept['evidence_refs']
        if not set(refs) <= set(source):
            raise Failure('evidence_error', 'Unknown source IDs cannot be repaired or discarded')
        unique = list(dict.fromkeys(refs))
        if unique != refs:
            changes.append({'concept_id':concept['concept_id'], 'original_evidence_refs':refs,
                            'normalized_evidence_refs':unique, 'removed_duplicates':len(refs)-len(unique)})
            concept['evidence_refs'] = unique
    return p.validate_discovery(json.dumps(row), case), changes


def saved_discovery(folder, cfg, case):
    candidates = []
    for path in (folder / 'attempts').glob(case['aid'] + '_discovery_*.json'):
        attempt = frozen.read(path)
        if attempt.get('status') != 'evidence_error': continue
        if (attempt.get('aid') != case['aid'] or attempt.get('stage') != 'discovery'
            or attempt.get('config_hash') != digest(cfg)
            or attempt.get('schema_hash') != digest(p.discovery_schema(case))):
            raise Failure('source', 'Saved discovery fingerprint differs')
        candidates.append((attempt.get('started_utc',''), attempt.get('retry_index',0), path, attempt))
    if not candidates: raise Failure('scope', 'Expected saved discovery evidence failures')
    _, _, path, attempt = max(candidates, key=lambda item:(item[0],item[1]))
    content = choice_content(attempt['raw_response'])
    try: row, changes = normalize_discovery(content, case)
    except Failure as exc:
        if exc.kind not in {'evidence_error','response_schema','discovery_duplicates','claim_state'}: raise
        return None, {'source_attempt':str(path), 'source_sha256':sha(path),
                      'saved_response_repairable':False, 'strict_validation_error':exc.kind}
    return row, {'source_attempt':str(path), 'source_sha256':sha(path),
                 'saved_response_repairable':True, 'transformations':changes}


class Adapter:
    def __init__(self, original, new, source_config, recovery_config, case, upstream, provenance):
        self.original = original
        self.new = GuardedClient(new)
        self.client = new
        self.source_config = source_config
        self.recovery_config = recovery_config
        self.case = case
        self.upstream = upstream
        self.provenance = provenance

    def call(self, aid, stage, messages, schema, validator):
        if stage == 'discovery':
            normalized, source = saved_discovery(self.original.output, self.source_config, self.case)
            self.provenance.append({'stage':stage, 'source':'saved_discovery_inspection', **source})
            if normalized is not None: return validator(json.dumps(normalized))
            def make(feedback):
                result = deepcopy(messages(feedback))
                result[0]['content'] += ('\nWithin each concept, cite each source ID at most once. '
                    'Use only IDs in the supplied clinical note; never invent or rename source IDs.')
                return result
            def validate(content):
                row, transformations = normalize_discovery(content, self.case)
                value = validator(json.dumps(row))
                if transformations:
                    self.provenance.append({'stage':'recovery_discovery', 'source':'new_response_exact_ref_deduplication',
                                            'transformations':transformations})
                return value
            return self.new.call(aid, 'recovery_discovery', make, schema, validate)
        if stage != 'triage': raise Failure('scope', 'Unexpected adapter stage')
        try: return self.new.call(aid, 'recovery_triage', messages, schema, validator)
        except Failure as exc:
            if exc.kind != 'attempts_exhausted': raise
            attempts = []
            for path in (self.client.output / 'attempts').glob(aid + '_recovery_triage_*.json'):
                attempt = frozen.read(path)
                if attempt.get('status') not in {'claim_state','coverage_error'}: continue
                if attempt.get('config_hash') != digest(self.recovery_config) or attempt.get('schema_hash') != digest(schema):
                    raise Failure('source', 'Recovery triage fingerprint differs')
                attempts.append((attempt.get('started_utc',''),path,attempt))
            if not attempts: raise
            _, path, attempt = max(attempts,key=lambda item:item[0])
            payload = json.loads(messages('')[1]['content'])
            row, changes = normalize_triage(choice_content(attempt['raw_response']),
                payload['discovered_concepts'], self.upstream['final_codes'])
            result = validator(json.dumps(row))
            self.provenance.append({'stage':'triage','source':'conservative_saved_response_normalization',
                'source_attempt':str(path),'source_sha256':sha(path),'transformations':changes})
            return result


def setup(root, output):
    cfg, cases, upstream, prompts = validation.load(root, 'COV8')
    selected = []; fingerprints = {}
    for name in ('runtime_cases.json','upstream_B1.json','prompts.json'):
        fingerprints[str(root / name)] = sha(root / name)
    for arm in frozen.ARMS:
        branch, other_cases, other_upstream, _ = validation.load(root,arm)
        if other_cases != cases or other_upstream != upstream: raise Failure('scope','Source arm inputs differ')
        folder = root / arm
        if not usage_summary(folder)['accounting_complete'] or any('finished_utc' not in frozen.read(f) for f in (folder/'sessions').glob('*.json')):
            raise Failure('accounting','Original workers must be finished with complete usage')
        files = [folder/'config.json', *list((folder/'records').glob('*.json')),
                 *list((folder/'attempts').glob('*.json')), *list((folder/'stages').glob('*.json')),
                 *list((folder/'sessions').glob('*.json'))]
        for path in files: fingerprints[str(path)] = sha(path)
        for aid, case in cases.items():
            record = load_record(folder/'records'/(aid+'.json'),digest(branch),digest(case))
            if record['status'] == 'ok': continue
            if arm != 'COV8' or record.get('error_kind') != 'attempts_exhausted':
                raise Failure('scope','Unexpected source failure')
            source_attempts = [frozen.read(f) for f in (folder/'attempts').glob(aid+'_*')]
            if not source_attempts or any(a.get('stage') != 'discovery' or a.get('status') != 'evidence_error' for a in source_attempts):
                raise Failure('scope','Only exhausted discovery evidence-validation failures are eligible')
            selected.append(aid)
    if len(selected) != 1: raise Failure('scope','Expected exactly one original COV8 failure')
    config = {'method':'clh_c_validation_discovery_recovery_20261129','validation':str(root),
        'selected_aids':selected,'script_sha256':sha(SCRIPT),'source_config_hash':digest(cfg),
        'source_fingerprints':fingerprints, 'settings':cfg['identity']['settings'], 'gold_in_runtime':False,
        'dependency_hashes':{str(validation.SCRIPT):sha(validation.SCRIPT),
                           str(validation.PROJECT/'recover_clh_c_full_20261128.py'):sha(validation.PROJECT/'recover_clh_c_full_20261128.py')},
        'policy':POLICY}
    target = output/'config.json'
    if target.exists():
        if frozen.read(target) != config: raise Failure('source_changed','Recovery source/configuration changed')
    else:
        if any(f.name != '.lock' for f in output.iterdir()): raise Failure('output','Use a fresh recovery directory')
        atomic_json(target,config)
    for name in ('records','attempts','stages','sessions'): (output/name).mkdir(exist_ok=True)
    return config,cfg,cases,upstream,prompts


def run(root, output):
    output.mkdir(parents=True,exist_ok=True)
    with ExitStack() as stack:
        for path, mode in [(output/'.lock',fcntl.LOCK_EX)]+[(root/a/'.lock',fcntl.LOCK_SH) for a in frozen.ARMS]:
            handle = stack.enter_context(path.open('a')); fcntl.flock(handle,mode|fcntl.LOCK_NB)
        cfg, original_cfg, cases, upstream, prompts = setup(root,output)
        aid = cfg['selected_aids'][0]; case = cases[aid]; target = output/'records'/(aid+'.json')
        if target.exists():
            record = load_record(target,digest(cfg),digest(case))
            if record['status'] != 'ok': raise Failure('inspect_failure','Inspect the saved recovery failure; budgets are not reset')
            print('Recovery already successful; no new inference sent.'); return 0
        original = frozen.Client(root/'COV8',cfg['settings'],digest(original_cfg))
        client = frozen.Client(output,cfg['settings'],digest(cfg))
        session = {'started_utc':now(),'mode':'inference'}
        session_path = output/'sessions'/(uuid.uuid4().hex+'.json')
        started = time.monotonic(); atomic_json(session_path,session); provenance=[]
        try:
            client.connect(); reference = frozen.Retriever()
            adapter = Adapter(original,client,original_cfg,cfg,case,upstream[aid],provenance)
            try: record = recover_note(case,upstream[aid],adapter,reference,prompts)
            except Failure as exc:
                record = {'status':'fallback_after_failure','error_kind':exc.kind,'error':str(exc),
                          'final_codes':upstream[aid]['final_codes'],'changes':[]}
            record['recovery_provenance'] = provenance
            frozen.save(output,cfg,case,record)
            print(json.dumps({'aid':aid,'status':record['status'],'error_kind':record.get('error_kind'),
                'saved_discovery_reused':any(p.get('saved_response_repairable') for p in provenance)}),flush=True)
        except (Exception,KeyboardInterrupt) as exc:
            session.update(stopped=getattr(exc,'kind',type(exc).__name__),error=str(exc))
            print(json.dumps({'stopped':session['stopped'],'error':str(exc)}),flush=True)
        finally:
            client.close(); original.close()
            session.update(finished_utc=now(),wall_seconds=time.monotonic()-started); atomic_json(session_path,session)
        record = load_record(target,digest(cfg),digest(case)) if target.exists() else None
        result = {'recovered_notes':int(record is not None and record['status']=='ok'),
            'preserved_original_successes':120, **usage_summary(output)}
        result['failed_or_incomplete'] = 1-result['recovered_notes']
        atomic_json(output/'summary.json',result); print(json.dumps(result,indent=2),flush=True)
        return int(result['failed_or_incomplete'] or not result['accounting_complete'])


def merge_rows(rows, aid, record, canon):
    result = deepcopy(rows)
    if len(result) != 121 or len({r['aid'] for r in result}) != 121:
        raise Failure('scope','Expected all 121 unique validation notes')
    selected = [r for r in result if r['aid']==aid]
    if len(selected) != 1 or record['status'] != 'ok': raise Failure('incomplete','Successful selected recovery required')
    codes = canon(record['final_codes'])
    if not set(selected[0]['B1']) <= set(codes): raise Failure('add_only','Recovery removed a B1 code')
    selected[0]['COV8'] = codes
    return result


def evaluate(output, destination):
    from clh_refinement_v2a_r1.reference import canonical_codes
    if destination.exists(): raise Failure('output','Use a fresh evaluation directory')
    cfg = frozen.read(output/'config.json'); root = Path(cfg['validation'])
    if cfg['script_sha256'] != sha(SCRIPT): raise Failure('source_changed','Recovery script changed')
    for path,value in {**cfg['source_fingerprints'], **cfg['dependency_hashes']}.items():
        if sha(Path(path)) != value: raise Failure('source_changed','Pinned source changed')
    for arm in frozen.ARMS: validation.load(root,arm)
    if not usage_summary(output)['accounting_complete'] or any('finished_utc' not in frozen.read(f) for f in (output/'sessions').glob('*.json')):
        raise Failure('accounting','Recovery has unresolved requests/sessions')
    aid = cfg['selected_aids'][0]; _,cases,_,_ = validation.load(root,'COV8')
    recovered = load_record(output/'records'/(aid+'.json'),digest(cfg),digest(cases[aid]))
    if recovered['status'] != 'ok': raise Failure('incomplete','Recovery not successful')
    original = output/'original_fallback_evaluation'
    if not original.exists():
        # The source evaluator writes all 121 notes with the old failure kept as
        # B1 fallback, then returns 1. This archived report is the merge input.
        with (output/'original_fallback_evaluation.log').open('w') as log, redirect_stdout(log):
            validation.evaluate(root,original)
    report = frozen.read(original/'evaluation.json')
    before = deepcopy(report['status'])
    reference = frozen.Retriever(); canon = lambda codes: canonical_codes(codes,reference.bank)
    rows = merge_rows(frozen.read(original/'canonical_inputs_private.json'),aid,recovered,canon)
    fields = ['V1','B1',*frozen.ARMS]; admissions = ev.group(rows,fields); results=[]
    for unit,sample in [('note',rows),('admission',admissions)]:
        for field in fields:
            results.append({'unit':unit,'variant':field, **ev.metrics(sample,field),
                'paired_changes_vs_B1':ev.changes([{**r,'baseline':r['B1']} for r in sample],field)})
    usage = ev.ledger([root/'COV8',output],set(cases))
    if not usage['accounting_complete']: raise Failure('accounting','Combined usage incomplete')
    cov = report['costs']['COV8']
    cov['new_validation_inference'] = usage
    cov['attributable_refinement_tokens'] = {k:report['B1_reference_refinement_tokens'][k]+usage['recorded_total_tokens'][k] for k in ev.TOKEN_KEYS}
    extra_seconds = sum(frozen.read(f)['wall_seconds'] for f in (output/'sessions').glob('*.json'))
    cov['worker_session_seconds'] += extra_seconds
    cov['recovery_session_seconds'] = extra_seconds
    cov['accounting_complete'] = cov['accounting_complete'] and usage['accounting_complete']
    report.update(complete_inference=True,original_status=before,recovery_config_hash=digest(cfg),
        results=results,bootstrap=ev.paired_bootstrap(admissions,10000),recovery_policy=POLICY,
        final_cov8_counts={'original_successes':120,'separately_recovered_successes':1,'successful_notes':121,
                           'failed_notes':0,'not_run':0},
        recovery_provenance=recovered.get('recovery_provenance',[]),
        failure_policy='All 121 notes included. One original discovery failure separately recovered; original failed attempts retained in costs.')
    # Keep the original per-arm status rather than making its original ledger appear fully successful.
    report['status_scope'] = 'Original worker summaries; use final_cov8_counts for merged recovery completion.'
    destination.mkdir(parents=True); atomic_json(destination/'evaluation.json',report)
    atomic_json(destination/'canonical_inputs_private.json',rows)
    print('\nFINAL RECOVERED VALIDATION: admission metrics')
    print('variant micro-F1 macro-F1 precision recall')
    for row in results:
        if row['unit']=='admission': print(row['variant'],*[f'{row[k]:.6f}' for k in ev.METRICS])
    print('COV8 tokens, including original failed and recovery attempts:',usage['recorded_total_tokens'])
    print('COV8 worker session seconds, including recovery:',cov['worker_session_seconds'])
    print('Evaluation:',destination)
    return int(not all(c['accounting_complete'] for c in report['costs'].values()))


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study-dir',type=Path)
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--evaluate',type=Path)
    args = parser.parse_args(); output = args.output_dir.resolve()
    if args.evaluate:
        if not output.is_dir(): parser.error('Recovery directory is absent')
        with ExitStack() as stack:
            cfg = frozen.read(output/'config.json'); root = Path(cfg['validation'])
            for folder in [output,*[root/a for a in frozen.ARMS]]:
                handle = stack.enter_context((folder/'.lock').open('a'))
                fcntl.flock(handle,fcntl.LOCK_SH|fcntl.LOCK_NB)
            return evaluate(output,args.evaluate.resolve())
    if not args.study_dir: parser.error('--study-dir is required for recovery')
    return run(args.study_dir.resolve(),output)


if __name__ == '__main__': raise SystemExit(main())

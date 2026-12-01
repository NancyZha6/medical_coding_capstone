"""Verify and reuse the completed v2 pilot and its separate recovery."""
from pathlib import Path
import json
from clh_refinement.data import Failure,digest
from clh_refinement.run import load_record
from clh_refinement.client import usage_summary
from clh_c_development_20261127_v2.run import load as load_pilot


def promote(configs,cases,upstream,prompts,pilot,recovery,read,sha):
    recovered_config=read(recovery/'config.json')
    if Path(recovered_config['pilot']).resolve()!=pilot or recovered_config['script_sha256']!=sha(Path(__file__).parent/'recovery.py'):
        raise Failure('reuse','Recovery source or pinned recovery code differs')
    for name,value in recovered_config['source_fingerprints'].items():
        if sha(Path(name))!=value:raise Failure('reuse','Original pilot changed after recovery')
    if not usage_summary(recovery)['accounting_complete'] or any('finished_utc' not in read(p) for p in (recovery/'sessions').glob('*.json')):
        raise Failure('reuse','Recovery has unconfirmed usage or sessions')
    reused={arm:{} for arm in configs}
    for arm,config in configs.items():
        pc,selected,pu,pp=load_pilot(pilot,arm)
        old,new=pc['identity'],config['identity']
        old_settings={k:v for k,v in old['settings'].items() if k!='base_url'}
        new_settings={k:v for k,v in new['settings'].items() if k!='base_url'}
        if pc['cohort']!='pilot' or len(selected)!=49 or pp!=prompts or old_settings!=new_settings or old['generation']!=new['generation'] or old['reference']!=new['reference']:
            raise Failure('reuse','Pilot prompt, reference, model or generation differs')
        if not usage_summary(pilot/arm)['accounting_complete'] or any('finished_utc' not in read(p) for p in (pilot/arm/'sessions').glob('*.json')):
            raise Failure('reuse','Pilot accounting/session is incomplete')
        if arm=='C24':
            required=config['identity']['settings']['initial_output_tokens']+64+256
            for aid in selected:
                attempts=[]
                for path in (pilot/arm/'attempts').glob(f'{aid}_controller_*.json'):
                    attempts.append(json.loads(path.read_text()))
                if attempts:
                    first=min(attempts,key=lambda row:row.get('retry_index',0))
                    context=first.get('actual_server_context')
                    prompt=first.get('prompt_tokens_preflight')
                    if type(context) is not int or type(prompt) is not int:
                        raise Failure('reuse','Cannot verify C24 pilot prompt budget under the new fallback policy')
                    if context-prompt < required:
                        raise Failure('reuse',f'C24 pilot {aid} would select a shallower candidate pool; rerun that pilot under v2')
        paths=[pilot/arm/'config.json'];failed=set()
        for aid,case in selected.items():
            if aid not in cases or digest(case)!=digest(cases[aid]) or digest(pu[aid])!=digest(upstream[aid]):
                raise Failure('reuse','Pilot clinical input differs')
            path=pilot/arm/'records'/f'{aid}.json';paths.append(path)
            row=load_record(path,digest(pc),digest(case))
            if row['status']!='ok':
                if arm!='COV8' or recovered_config['source_config_hash']!=digest(pc):raise Failure('reuse','Unexpected pilot failure')
                failed.add(aid);replacement=recovery/'records'/f'{aid}.json';paths.append(replacement)
                row=load_record(replacement,digest(recovered_config),digest(case))
                if row['status']!='ok':raise Failure('reuse','Recovery note is not successful')
                row={**row,'reused_recovery_record_hash':row['record_hash']}
            reused[arm][aid]={**row,'reused_pilot_endpoint':old['settings']['base_url']}
        if arm=='COV8' and failed!=set(recovered_config['selected_aids']):raise Failure('reuse','Recovery failure set differs')
        paths+=list((pilot/arm/'attempts').glob('*.json'))
        if arm=='COV8':paths+=[recovery/'config.json',*list((recovery/'attempts').glob('*.json'))]
        config.update(pilot_source=str(pilot),pilot_recovery=str(recovery) if arm=='COV8' else None,
            pilot_config_hash=digest(pc),pilot_fingerprints={str(p):sha(p) for p in paths},
            execution_policy='Original v2 initial requests; pinned general recovery on failure; preserve 49 pilot outputs including two separately recovered COV8 outputs')
    return reused

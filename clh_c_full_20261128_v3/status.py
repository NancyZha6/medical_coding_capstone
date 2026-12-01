"""Read saved progress only; no generation, server or hardware operations."""
import argparse
import json
from pathlib import Path
from .run import ARMS,read
from clh_refinement.client import usage_summary


def status(root):
    total=len(read(root/'runtime_cases.json'))
    for arm in ARMS:
        folder=root/arm;records=[read(p) for p in (folder/'records').glob('*.json')]
        success=sum(r['status']=='ok' for r in records)
        reused=sum('reused_pilot_record_hash' in r for r in records)
        queue=read(folder/'queue_state.json') if (folder/'queue_state.json').exists() else {'status':'prepared_or_preflight'}
        usage=usage_summary(folder)
        print(json.dumps({'arm':arm,'queue':queue['status'],'successful_notes':success,
            'total_notes':total,'reused_pilot_notes':reused,'new_successful_notes':success-reused,
            'failed_notes':len(records)-success,'not_run':total-len(records),
            'new_recorded_tokens':usage['recorded_api_tokens_all_attempts']['total_tokens'],
            'unfinished_requests':usage['unfinished_requests'],'accounting_complete':usage['accounting_complete']}))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--study-dir',type=Path,required=True)
    a=p.parse_args();status(a.study_dir.resolve())

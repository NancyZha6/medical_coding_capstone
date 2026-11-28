"""Study expenditure: count new pilot/development requests once, not branch attribution."""
import json
from pathlib import Path
import sys
import time

from clh_refinement.client import usage_summary
from clh_refinement.data import atomic_json
from .study import shared_cost


def rollup(root, started, exit_code):
    totals={k:0 for k in ('prompt_tokens','completion_tokens','total_tokens')}
    runs={};aids=set();ledgers=None;complete=True
    for label in ('pilot','development'):
        folder=root/label
        if not (folder/'config.json').exists():
            complete=False;continue
        config=json.loads((folder/'config.json').read_text())
        aids.update(config['aids']);ledgers=config['audit_ledgers']
        branches={}
        for branch in ('b1','b2'):
            usage=usage_summary(folder/branch)
            for k in totals:totals[k]+=usage['recorded_api_tokens_all_attempts'][k]
            summary_path=folder/branch/'summary.json'
            summary=json.loads(summary_path.read_text()) if summary_path.exists() else {}
            branches[branch]={'usage':usage,'completed_notes':summary.get('completed_notes',0),
                'failed_or_incomplete':summary.get('failed_or_incomplete',len(config['aids']))}
            complete &= usage['accounting_complete'] and branches[branch]['failed_or_incomplete']==0
        runs[label]=branches
    report={'new_api_tokens_pilot_and_development':totals,'runs':runs,
        'historical_auditor_cost_unique_notes':shared_cost([Path(p) for p in ledgers],aids) if ledgers else None,
        'coordinator_wall_seconds':time.time()-started,'coordinator_exit_code':exit_code,
        'complete':bool(complete and exit_code==0),
        'scope':'New API requests include pilot plus development, both branches, each attempt once. Historical audits counted once per unique note. Excludes old CLH/R1/gold analysis, server startup and server idle time. Coordinator wall includes preparation, pilot, development, waiting and evaluation; do not sum overlapping worker walls.'}
    atomic_json(root/'study_costs.json',report)
    print('Study expenditure:',root/'study_costs.json',flush=True)
    return report


if __name__=='__main__':rollup(Path(sys.argv[1]),float(sys.argv[2]),int(sys.argv[3]))

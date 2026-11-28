"""Development recovery -> printed metrics -> concurrent validation, once."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from clh_refinement.data import Failure,atomic_json
from clh_refinement.client import usage_summary
from .common import release

PROJECT=Path(__file__).resolve().parent.parent


def call(*args):
    subprocess.run([str(a) for a in args],check=True,cwd=PROJECT)


def validate_gate(report):
    if not report.get('complete_inference') or report.get('selected_notes')!=355 or report.get('selected_admissions')!=183:
        raise Failure('development_gate','Expected complete development evaluation before validation')
    for variant in ('b1','b2'):
        if not any(r['unit']=='admission' and r['variant']==variant for r in report['results']):
            raise Failure('development_gate','Development primary metrics are missing')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--study-dir',type=Path,default=Path('/scratch/yz705/clh_b1_b2_wXz91k1l/development'))
    p.add_argument('--previous-recovery',type=Path,default=Path('/scratch/yz705/clh_b2_recovery_995nJIza'))
    p.add_argument('--cost-only-runs',nargs='*',type=Path,default=[])
    p.add_argument('--session',default='clh_benchmark')
    a=p.parse_args();root=a.root.resolve();root.mkdir(parents=True,exist_ok=True)
    release();py=sys.executable;started=time.monotonic()
    with (root/'.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        marker=root/'workflow_state.json'
        if marker.exists():raise Failure('workflow_exists','Workflow already started; inspect or resume its existing workers without launching another workflow')
        state={'status':'development_recovery','pid':os.getpid()};atomic_json(marker,state)
        try:
            call(py,'-u','-m','clh_b_compact_20261127.development','--study-dir',a.study_dir,
                '--previous-recovery',a.previous_recovery,'--output-dir',root/'development',
                '--cost-only-runs',*a.cost_only_runs)
            report=json.loads((root/'development/evaluation/evaluation.json').read_text())
            validate_gate(report)
            print('Development complete. Primary metrics are shown above. Starting the predefined validation comparison.',flush=True)
            validation=root/'validation'
            call(py,'-u','-m','clh_b_compact_20261127.study','prepare','--study-dir',validation,'--all-notes')
            state['status']='validation_running';atomic_json(marker,state)
            for branch in ('b1','b2'):
                # shlex.join preserves literal paths in the detached command.
                import shlex
                command=shlex.join(['bash',str(PROJECT/'clh_b_compact_20261127/worker.sh'),str(validation),branch])
                call('tmux','new-window','-d','-t',a.session,'-n','compact-val-'+branch,command)
            while True:
                exits=[validation/b/'exit_code.txt' for b in ('b1','b2')]
                if any(p.exists() and p.read_text().strip()!='0' for p in exits):
                    raise Failure('validation_failed','Inspect branch logs; another already active branch may continue')
                if all(p.exists() for p in exits):break
                print('Validation active. Logs:',validation,flush=True);time.sleep(30)
            call(py,'-u','-m','clh_b_compact_20261127.study','evaluate','--study-dir',validation)
            state['status']='complete'
        except (Exception,KeyboardInterrupt) as exc:
            state.update(status='stopped',error=str(exc));raise
        finally:
            state['coordinator_wall_seconds']=time.monotonic()-started;atomic_json(marker,state)


if __name__=='__main__':main()

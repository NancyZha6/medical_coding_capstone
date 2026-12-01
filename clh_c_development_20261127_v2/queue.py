"""Sequential stop-on-failure workers on one already-running API."""
import argparse
import fcntl
from pathlib import Path
import subprocess
import sys
from clh_refinement.data import atomic_json
from .run import ARMS,now


def run_queue(root,arms):
    with (root/('queue_'+'_'.join(arms)+'.lock')).open('a') as handle:
        fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for i,arm in enumerate(arms):
            atomic_json(root/arm/'queue_state.json',{'status':'running','started_utc':now()})
            command=[sys.executable,'-m','clh_c_development_20261127_v2.run','worker',
                     '--study-dir',str(root),'--arm',arm]
            with (root/arm/'console.log').open('a') as log:
                result=subprocess.run(command,stdout=log,stderr=subprocess.STDOUT)
            (root/arm/'exit_code.txt').write_text(str(result.returncode)+'\n')
            atomic_json(root/arm/'queue_state.json',{'status':'complete' if result.returncode==0 else 'failed',
                'exit_code':result.returncode,'finished_utc':now()})
            if result.returncode:
                for pending in arms[i+1:]:
                    atomic_json(root/pending/'queue_state.json',{'status':'blocked','blocked_by':arm})
                return result.returncode
    return 0


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--study-dir',type=Path,required=True)
    p.add_argument('--arms',choices=ARMS,nargs='+',required=True);a=p.parse_args()
    if len(a.arms)!=len(set(a.arms)):p.error('Duplicate queue arm')
    raise SystemExit(run_queue(a.study_dir.resolve(),a.arms))

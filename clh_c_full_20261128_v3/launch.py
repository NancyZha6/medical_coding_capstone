"""Two tmux queues: C08 -> C24 on one API, COV8 on a separate API."""
import argparse
import shlex
import subprocess
import sys
from pathlib import Path
from clh_refinement.data import Failure,digest,atomic_json
from .run import load,read,ARMS


def launch(root,session):
    suffix=digest(str(root))[:8];configs={}
    if subprocess.run(['tmux','has-session','-t',session],capture_output=True).returncode:
        raise Failure('tmux','The requested existing tmux session is absent')
    existing=subprocess.check_output(['tmux','list-windows','-t',session,'-F','#{window_name}'],text=True).splitlines()
    queues=[('c_full_'+arm.lower()+'_'+suffix,[arm]) for arm in ARMS]
    if any(name in existing for name,_ in queues):raise Failure('tmux','A queue window already exists; inspect it')
    for arm in ARMS:
        config,cases,_,_=load(root,arm);configs[arm]=config
        report=read(root/arm/'preflight.json')
        if report.get('stopped') or report.get('config_hash')!=digest(config) or {r['aid'] for r in report['static_requests']}!={a for a,c in cases.items() if not (root/arm/'records'/f'{a}.json').exists() or read(root/arm/'records'/f'{a}.json')['status']!='ok'}:
            raise Failure('preflight','All three arms require complete preflight for the current config')
        if (root/arm/'console.log').exists():raise Failure('resume','Existing worker log found; inspect before resuming')
    endpoint=lambda arm:configs[arm]['identity']['settings']['base_url']
    if len({endpoint(a) for a in ARMS})!=3:
        raise Failure('endpoint','All three concurrent arms require distinct APIs')
    for arm in ARMS:
        atomic_json(root/arm/'queue_state.json',{'status':'queued','waits_for':None})
        (root/arm/'console.log').write_text('Queued. No inference request sent by the launcher.\n')
    for name,arms in queues:
        window=subprocess.check_output(['tmux','new-window','-d','-P','-F','#{window_id}',
            '-t',session,'-n',name],text=True).strip()
        invocation=shlex.join([sys.executable,'-m','clh_c_full_20261128_v3.queue',
            '--study-dir',str(root),'--arms',*arms])
        command='cd '+shlex.quote(str(Path(__file__).resolve().parent.parent))+' && '+invocation
        command+=' > '+shlex.quote(str(root/(name+'_queue.log')))+' 2>&1'
        subprocess.run(['tmux','send-keys','-t',window,'-l',command],check=True)
        subprocess.run(['tmux','send-keys','-t',window,'Enter'],check=True)
        print('Window:',name,'queue:',','.join(arms),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--study-dir',type=Path,required=True)
    p.add_argument('--session',default='clh_benchmark');a=p.parse_args();launch(a.study_dir.resolve(),a.session)

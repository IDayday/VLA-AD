"""Durable new-node supervisor. The old-node release service runs independently."""

from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
from pathlib import Path
import subprocess
import sys
from time import sleep

import expansion_dec07_node as remote


HERE = Path(__file__).resolve().parent
MANAGER = HERE/'expansion_dec07.py'
DISPATCH = HERE/'expansion_dec07_dispatch.py'
NAVSAFE = HERE/'expansion_dec07_navsafe.py'
MONITOR = remote.WORKSPACE/'dlc-job-monitor/wait_for_jobs.py'
LOG = remote.ROOT/'supervision'


def bounded(cmd, seconds):
    try:
        return subprocess.run(cmd,cwd=remote.TASK,timeout=seconds,capture_output=True,text=True)
    except subprocess.TimeoutExpired:
        return None


def tick(job):
    out = bounded([sys.executable,'-B',str(MANAGER),'tick','--job',job],270)
    if out is None:
        return {'job':job,'status':'TICK_TIME_LIMIT','time':remote.timestamp()}
    if out.returncode:
        # Preserve the failure class without keeping raw CLI or credential output.
        last = out.stderr.strip().splitlines()
        safe = last[-1].split(':',1)[0] if last else 'process_exit'
        return {'job':job,'status':'TICK_ERROR','error_class':safe,'time':remote.timestamp()}
    return json.loads(out.stdout.strip().splitlines()[-1])


def supervise(*, intake_only=False):
    with (LOG/'worker.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        remote.write(LOG/'START.json',{'time':remote.timestamp(),'intake_only':True,
                     'jobs':remote.JOBS,'older_node_release_controls_are_external':True})
        while True:
            with ThreadPoolExecutor(max_workers=3) as workers:
                results = list(workers.map(tick,remote.JOBS))
            for row in results:
                status = row['status']
                if status in ('NEEDS_ACKNOWLEDGMENT','VPC_MISMATCH','REMOTE_BOOT_STATE_UNKNOWN'):
                    path = LOG/f'{row["job"]}-human-action.json'
                    if not path.is_file() or remote.read(path).get('status')!=status:
                        remote.write(path,{**row,'action_scope':'read pai-dsw-connect decision; no approval or credential automation'})
            ready = [x['job'] for x in results if x['status']=='ADMITTED_REAL_16']
            if not intake_only and NAVSAFE.is_file():
                nav = bounded([sys.executable,'-B',str(NAVSAFE),*ready],180)
                if nav is None:
                    stamp = {'status':'HARD_B_NAVSAFE_COORDINATOR_TIME_LIMIT'}
                elif nav.returncode or not nav.stdout.strip():
                    last = nav.stderr.strip().splitlines()
                    safe = last[-1].split(':',1)[0] if last else 'process_exit'
                    stamp = {'status':'HARD_B_NAVSAFE_COORDINATOR_ERROR','error_class':safe}
                else:
                    stamp = json.loads(nav.stdout.strip().splitlines()[-1])
                remote.write(LOG/'navsafe-latest.json',{**stamp,'time':remote.timestamp()})
            if not intake_only and ready and DISPATCH.is_file():
                transfer = bounded([sys.executable,'-B',str(DISPATCH),'tick',*ready],120)
                if transfer is None:
                    transfer_status = {'status':'HANDOFF_COMMAND_TIME_LIMIT'}
                else:
                    transfer_status = {'status':'HANDOFF_COMMAND_RETURNED','returncode':transfer.returncode}
                    if not transfer.returncode and transfer.stdout.strip():
                        transfer_status.update(json.loads(transfer.stdout.strip().splitlines()[-1]))
                remote.write(LOG/'science-latest.json',{**transfer_status,'time':remote.timestamp(),'admitted_jobs':ready})
            remote.write(LOG/'LIVE.json',{'time':remote.timestamp(),'tasks':results,
                         'ready':ready,'cutoff_does_not_end_new_intake':True})
            queued = []
            for row in results:
                path = remote.ROOT/row['job']/'cloud-latest.json'
                if row['status']=='WAITING_CLOUD_RUNNING' and path.is_file() and remote.read(path)['status'] in (
                        'Creating','Queuing','Bidding'):
                    queued.append(row['job'])
            if queued:
                directory = LOG/'platform-waits'/remote.timestamp().replace(':','').replace('.','')
                status = bounded([sys.executable,'-B',str(MONITOR),*queued,'--poll-seconds','15',
                                  '--timeout-seconds','60','--run-dir',str(directory)],80)
                if status is not None and status.returncode==0:
                    # A public status transition should be followed up without an extra delay.
                    continue
            sleep(30)


if __name__=='__main__':
    LOG.mkdir(exist_ok=True,parents=True)
    if sys.argv[1:] not in ([], ["--intake-only"]):
        raise SystemExit("usage: expansion_dec07_supervisor.py [--intake-only]")
    supervise(intake_only=sys.argv[1:] == ["--intake-only"])

"""Independent CPU orchestration and publication for the fixed R33 agenda.

This service never starts or changes any R32 process. Device work is submitted
only when a ready R33 job exists and no R33 device worker/job owns the resource.
"""
from concurrent.futures import ThreadPoolExecutor
import datetime
import fcntl
import gzip
import json
import os
from pathlib import Path
import subprocess
import time

from jobs import agenda,read_states,guard
from panels import output,save_json
from calls33 import totals
from io33 import retry_io

HERE=Path(__file__).resolve().parent
REPO=HERE.parents[2]
MODES={'cache':('counters',['--workers','2','--follow','--poll','120']),
       'packet':('packets',['--follow','--poll','180']),
       'device':('worker1',[])}
JOBS={mode:list(agenda(mode,(5,10,15,20),('dev','extra'),'ABCDEF')) for mode in MODES}


def busy(path):
    with path.open('a') as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            return True
    return False


def launch(mode):
    name,args=MODES[mode]
    with (output()/'logs'/('service-'+mode+'.log')).open('ab') as log:
        return subprocess.Popen(['bash','run.sh',mode,'--name',name,*args],cwd=HERE,
                stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)


def snapshot():
    states=read_states()
    view={}
    for mode,items in JOBS.items():
        group=dict(finished=[],running=[],ready=[],waiting=[])
        for job in items:
            if job.dest.exists():
                name='finished'
            elif busy(output()/'locks'/(job.name+'.lock')):
                name='running'
            elif job.ready(states):
                name='ready'
            else:
                name='waiting'
            group[name].append(job.name)
        view[mode]=group
    return view


def publish(view):
    results=HERE.parent/'noisemap33-results'
    results.mkdir(exist_ok=True)
    counts=totals()
    logical=0
    for mode,items in JOBS.items():
        for job in items:
            if job.name not in view[mode]['finished']:
                continue
            def read():
                with gzip.open(job.dest,'rt') as f:
                    return json.load(f)
            logical+=retry_io(read)['data'].get('supplementary_calls',0)
    counts['logical_supplementary_calls_completed_jobs']=logical
    counts['observed_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat()
    incidents=output()/'private'/'incidents.json'
    notes=retry_io(lambda:json.loads(incidents.read_text())) if incidents.exists() else []
    counts['accounting_notes']=notes
    save_json(results/'calls.json',counts)
    errors=[]
    done={name for group in view.values() for name in group['finished']}
    for path in (output()/'private'/'errors').glob('*.json'):
        error=retry_io(lambda:json.loads(path.read_text()))
        errors.append(dict(job=error['job'],error_type=error['error_type'],
                           resolved=error['job'] in done))
    save_json(results/'technical.json',dict(jobs=view,errors=errors,incidents=notes,
         isolation='independent checkout and private outputs; R32 inputs read only',
         scheduling='two CPU cache slots; one packet slot; device tasks are opportunistic under the R34-first controller; no device follow loop',
         accounting='per-row plan and simulator-state caches avoid repeated successful work on retry'))
    lines=['# R33 execution record','',f"Recorded UTC: {counts['observed_utc']}",'',
       'Seed 901931. X/Y/Z use the fixed R33 formulas, panels, epochs and keys. No training, parameter fitting, result analysis, checkpoint selection or subjective annotation is performed.','',
       'This is an independent checkout and private output root. R33 reads existing R32 queue states, completed scores, checkpoints, features and maps only. The separate resource controller follows the latest user scheduling decision; R33 has no dedicated device reservation.','',
       '| Task class | Completed | Running | Ready | Waiting |',
       '|---|---:|---:|---:|---:|']
    for mode in MODES:
        group=view[mode]
        lines.append('| '+mode+' | '+' | '.join(str(len(group[k])) for k in ('finished','running','ready','waiting'))+' |')
    lines+=['',f"Returned or persisted trajectory generations: {counts['totals']['generated']}. Returned or persisted simulated trajectory scores: {counts['totals']['scored']}. Logical supplementary calls for completed jobs: {logical}. Calls for unfinished work and recorded retry returns are reported separately in calls.json.",'',
        'Runtime adaptations are confined to R33: bounded transient-I/O retries, independent orchestration, per-job retry scheduling, returned-call accounting and per-row reuse of generated plans and simulator states. Mathematical event definitions and semantic thresholds are unchanged.','',
        'New checkpoints are consumed independently per completed arm. Epochs 5/10/15/20 and final extra jobs remain in the original agenda. Under the latest user resource decision, R33 has no dedicated device reservation. The R34-first controller submits opportunistic work and requests saved-row yielding when higher-priority work is ready. CPU caches and publication continue.','',
        'Public output contains fixed additive counts and sanitized task state only. Models, identifiers, per-frame outputs, tracks, maps, private locations, review packets and blind mappings remain private. Packet counts describe unlabelled material, with zero reviewers assigned.']
    if notes:
        lines+=['','The original R33 device coordinator encountered transient OSError errno 116 and ended an in-progress semantic job. The persisted prefix was reused. Before per-request call logging was enabled, the last interrupted row could contain up to 16 unrecorded generation calls; that historical interruption overhead is not filled with an inferred value. This accounting limitation is retained in calls.json. R32 was not changed.']
    (results/'RUN.md').write_text('\n'.join(lines)+'\n')
    subprocess.run(['git','add','--','research/recogdrive-pareto/noisemap33-replay'],cwd=REPO,check=True)
    changed=subprocess.run(['git','diff','--cached','--quiet','--','research/recogdrive-pareto/noisemap33-replay'],cwd=REPO)
    if changed.returncode:
        subprocess.run(['git','commit','-m','R33: isolate orchestration and account replay calls','--',
                        'research/recogdrive-pareto/noisemap33-replay'],cwd=REPO,check=True)
    subprocess.run(['bash','publish.sh'],cwd=HERE,check=True)


def main():
    os.environ.setdefault('G',os.environ.get('R33_BASE',str(REPO)))
    os.environ['R33_PUBLISH']='1'
    guard()
    children={}
    retry_at={}
    previous=None
    publication=None
    target=None
    with (output()/'locks'/'service.lock').open('a') as lock, ThreadPoolExecutor(1) as pool:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while True:
            try:
                now=time.monotonic()
                for mode,proc in list(children.items()):
                    rc=proc.poll()
                    if rc is not None:
                        del children[mode]
                        if rc:
                            retry_at[mode]=now+60
                        print(mode,'exit',rc,flush=True)
                view=snapshot()
                for mode,(name,_) in MODES.items():
                    if mode=='device' and os.environ.get('R33_DEVICE_ENABLED','1')!='1':
                        continue
                    if len(view[mode]['finished'])==len(JOBS[mode]):
                        continue
                    if busy(output()/'locks'/(mode+'-'+name+'.lock')):
                        continue
                    if now<retry_at.get(mode,0):
                        continue
                    if mode=='device' and (not view[mode]['ready'] or view[mode]['running']):
                        continue
                    children[mode]=launch(mode)
                    print('started',mode,flush=True)
                observed=tuple((mode,tuple(view[mode]['finished']),tuple(view[mode]['running'])) for mode in MODES)
                if publication is not None and publication.done():
                    try:
                        publication.result()
                        previous=target
                    except Exception as exc:
                        print('publication',type(exc).__name__,flush=True)
                    publication=None
                if publication is None and observed!=previous:
                    target=observed
                    publication=pool.submit(publish,view)
                complete=all(len(view[mode]['finished'])==len(JOBS[mode]) for mode in MODES)
                if complete and publication is None and observed==previous:
                    return
            except Exception as exc:
                print('service',type(exc).__name__,flush=True)
            time.sleep(15)


if __name__=='__main__':
    os.umask(0o077)
    main()

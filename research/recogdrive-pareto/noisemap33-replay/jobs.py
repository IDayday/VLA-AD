"""R33 sidecar. Read the coordinator ledger, never call the R32 scheduler."""
from dataclasses import dataclass
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import signal

from panels import Panel, output, root, NODE, save_json, swaps, transitions
from io33 import retry_io


@dataclass(frozen=True)
class Job:
    kind: str
    panel: str
    arm: str
    epoch: int

    @property
    def name(self):
        return f'{self.kind}-{self.panel}-{self.arm}-{self.epoch:02}'

    @property
    def dest(self):
        return output()/'public'/(self.name+'.json.gz')

    def ready(self, states):
        def done(a):
            tag=f'{self.panel}/{a}/{self.epoch if a!="D0" else 0:02}'
            return states[NODE[a]].get('finished',{}).get(tag)==0
        if not done('D0'):
            return False
        if self.kind=='packet':
            return all(Job('semantic','dev',a,self.epoch).dest.exists() for a in 'ABCDEF')
        if self.kind in ('swaps','live'):
            return done('E') and done('F')
        if self.kind=='sample':
            return True
        if self.kind in ('fresh','semantic') and self.arm!='D0':
            if not Job(self.kind,self.panel,'D0',0).dest.exists():
                return False
        return done(self.arm)


def agenda(mode,epochs,panels,arms):
    if 'dev' in panels and mode!='packet':
        for kind in (['sample'] if mode=='cache' else ['semantic','fresh']):
            yield Job(kind,'dev','D0',0)
    for e in epochs:
        for panel in panels:
            if panel=='extra' and e!=20:
                continue
            if mode=='packet':
                if panel=='dev':
                    yield Job('packet','dev','all',e)
                continue
            choices = ('swaps','loss') if mode=='cache' else (
                ('live','semantic','fresh') if panel=='dev' else ('live',))
            for k in choices:
                for arm in ('EF' if k in ('swaps','live') else 'AEFDBC'):
                    if arm in arms:
                        yield Job(k,panel,arm,e)


def execute(j):
    panel=Panel(j.panel)
    if j.kind=='packet':
        from blind import combine
        payload=combine(j.epoch)
    elif j.kind=='sample':
        idx=panel.subset()
        payload=dict(n=len(idx),counts=panel.group({'requests':panel.support[idx]},idx))
    elif j.kind=='loss':
        payload=transitions(panel,j.arm,j.epoch,panel.read(j.arm,j.epoch))
    elif j.kind=='swaps':
        payload=swaps(panel,{a:panel.read(a,j.epoch) for a in 'EF'},j.arm)
    else:
        from replay33 import x_live, y_fresh, z_semantic
        fn={'live':x_live,'fresh':y_fresh,'semantic':z_semantic}[j.kind]
        payload=fn(panel,j.arm,j.epoch)
    save_json(j.dest,dict(schema='R33-1',seed=901931,job=j.__dict__,data=payload))


def read_states():
    result={}
    for name in 'ab':
        try:
            result[name]=retry_io(lambda:json.loads((root(name)/'queue.json').read_text()))
        except FileNotFoundError:
            result[name]={}
    return result


def worker(args):
    job=Job(*args[:3],int(args[3]))
    # Competing R33 workers share one new lock per job, never R32's node.lock.
    with (output()/'locks'/(job.name+'.lock')).open('a') as handle:
        try:
            fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            return 75
        if job.dest.exists():
            return 0
        def interrupted(*_):
            raise InterruptedError('R33 worker interrupted')
        signal.signal(signal.SIGTERM,interrupted)
        try:
            execute(job)
        except Exception as exc:
            save_json(output()/'private'/'errors'/(job.name+'.json'),
                      dict(job=job.name,error_type=type(exc).__name__,time=int(time.time())))
            raise
        return 0


def guard():
    out=output().resolve()
    protected=[root(n).parent.resolve() for n in 'ab']+[Path(os.environ['G']).resolve(),Path(__file__).resolve().parent]
    if Path(__file__).resolve().parent.name=='noisemap33-replay':
        protected.append(Path(__file__).resolve().parents[3])
    if os.environ.get('RUNTIME32'):
        protected.append(Path(os.environ['RUNTIME32']).resolve())
    if not output().is_absolute() or any(p==out or p in out.parents or out in p.parents for p in protected):
        raise SystemExit('OUT33 must be an absolute private directory separate from the checkout and R32')
    for name in ('locks','logs','public','state'):
        (out/name).mkdir(exist_ok=True,parents=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=['cache','device','packet'])
    p.add_argument('--follow',action='store_true',help='wait for future R32 epoch jobs')
    p.add_argument('--epochs',nargs='+',type=int,choices=[5,10,15,20],default=[5,10,15,20])
    p.add_argument('--panels',nargs='+',choices=['dev','extra'],default=['dev','extra'])
    p.add_argument('--arms',default='ABCDEF')
    p.add_argument('--workers',type=int,choices=[1,2],default=None)
    p.add_argument('--poll',type=int,default=90)
    p.add_argument('--name',default='main')
    args=p.parse_args()
    if not args.name.replace('-','').replace('_','').isalnum() or not args.arms or set(args.arms)-set('ABCDEF'):
        p.error('use an alphanumeric name and A-F arms')
    if args.mode=='device' and (os.environ.get('R33_EXCLUSIVE')!='1' or not os.environ.get('CUDA_VISIBLE_DEVICES') or
                               ',' in os.environ['CUDA_VISIBLE_DEVICES'] or args.workers==2):
        p.error('one scheduler-assigned R33-only device required per worker')
    guard()
    slots=args.workers or (2 if args.mode=='cache' else 1)
    todo=list(dict.fromkeys(agenda(args.mode,args.epochs,args.panels,args.arms)))
    label=args.mode+'-'+args.name
    status=output()/'state'/(label+'.json')
    lock=(output()/'locks'/(label+'.lock')).open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    active={}
    failures={}
    attempts={}
    retry_at={}
    other=set()
    def write(pending):
        save_json(status,dict(worker=label,mode=args.mode,finished=[j.name for j in todo if j.dest.exists()],
                  running=[j.name for j in active],waiting=[j.name for j in pending],
                  failed={j.name:rc for j,rc in failures.items() if not j.dest.exists()},
                  last_update_utc=int(time.time())))
    try:
        while True:
            if args.mode=='device' and (output()/'state'/'device-yield').exists():
                # R34 has priority. Each child preserves its per-row products.
                for proc in active.values():
                    if proc.poll() is None:
                        proc.terminate()
                for proc in active.values():
                    proc.wait()
                return 75
            for j,proc in list(active.items()):
                rc=proc.poll()
                if rc is None:
                    continue
                del active[j]
                if rc==75:
                    other.add(j)
                elif rc:
                    failures[j]=rc
                    attempts[j]=attempts.get(j,0)+1
                    retry_at[j]=time.monotonic()+min(300,30*attempts[j])
                print(j.name,'exit',rc,flush=True)
            states=read_states()
            pending=[]
            for j in todo:
                if j in active or j.dest.exists():
                    continue
                if j in failures:
                    if args.mode=='device':
                        continue
                    if time.monotonic()<retry_at[j]:
                        pending.append(j)
                        continue
                    del failures[j]
                if len(active)==slots or j in other or not j.ready(states):
                    pending.append(j)
                    continue
                cmd=[sys.executable,'-Bu',__file__,'_worker',j.kind,j.panel,j.arm,str(j.epoch)]
                with (output()/'logs'/(j.name+'.log')).open('ab') as f:
                    active[j]=subprocess.Popen(cmd,stdout=f,stderr=f)
                print(j.name,'start',flush=True)
            write(pending)
            if active:
                time.sleep(1)
                continue
            if not pending or not args.follow:
                return int(any(not j.dest.exists() for j in failures))
            # A failed prerequisite is retried on the next R33 invocation.
            stuck=[j for j in pending if Job(j.kind,j.panel,'D0',0) in failures]
            if len(stuck)==len(pending):
                return 1
            time.sleep(max(args.poll,15))
            other.clear()
    finally:
        for proc in active.values():
            if proc.poll() is None:
                proc.terminate()


if __name__=='__main__':
    if sys.argv[1:2]==['_worker']:
        sys.exit(worker(sys.argv[2:]))
    sys.exit(main())

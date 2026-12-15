"""One public worker with one Super instance per assigned device."""
from base import *
import subprocess, sys, time, signal, fcntl, errno
POOL=ROOT.parents[1]/'compute-pool'
sys.path.insert(0,str(POOL))
from poollib.monitor import progress
devs=os.environ['CUDA_VISIBLE_DEVICES'].split(',')
assert len(set(devs))==len(devs)==16 and all(devs)
job=os.environ['COMPUTE_POOL_TASK']
out=WORK/'pilot'
out.mkdir(exist_ok=True)
lease=(out/'lease').open('a')
fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
total=read(REC/'freeze.json')['n']
start=time.monotonic()
procs=[]
def current_states():
    result=[]
    for i in range(16):
        f=out/f'rank-{i:02d}.json'
        for attempt in range(5):
            try:
                result.append(read(f))
                break
            except FileNotFoundError:break
            except OSError as exc:
                if attempt==4 or exc.errno not in [errno.ESTALE,errno.EIO,errno.ETIMEDOUT]:raise
                time.sleep(.05*2**attempt)
    return result

def stop(*_):
    raise InterruptedError('worker was interrupted')
signal.signal(signal.SIGTERM,stop)
signal.signal(signal.SIGINT,stop)
try:
    progress(0,total,'super-4s')
    for rank,dev in enumerate(devs):
        cache=out/f'cache-{rank:02d}'
        cache.mkdir(exist_ok=True)
        with (out/f'{job}-{rank:02d}.log').open('w') as log:
            procs.append(subprocess.Popen([sys.executable,'-B','-u',str(ROOT/'code/label4.py'),'pilot',str(rank),str(len(devs))],
                stdout=log,stderr=subprocess.STDOUT,env=dict(os.environ,CUDA_VISIBLE_DEVICES=dev,XDG_CACHE_HOME=str(cache))))
        time.sleep(.45)
    prev=0
    while True:
        codes=[p.poll() for p in procs]
        if any(x not in (None,0) for x in codes):raise RuntimeError(f'rank errors {codes}')
        states=current_states()
        n=max(prev,sum(x['n'] for x in states))
        progress(n,total,'super-4s')
        info=dict(job=job,node=os.environ['COMPUTE_POOL_NODE'],elapsed=time.monotonic()-start,n=n,total=total,failed=sum(x['failed'] for x in states),
            parity=len(list(out.glob('parity-*.json'))),finished=codes.count(0))
        dump(REC/'live.json',info)
        if n!=prev:print(info)
        prev=n
        if codes.count(0)==16:break
        time.sleep(10)
    assert n==total and len(states)==16 and all(x['phase']=='complete' for x in states)
    assert all(all(read(out/f'parity-{i:02d}.json')['checks'].values()) for i in range(16))
    rows=read(DATA/'roster.json')
    for r in rows:
        d=read(out/(r['token']+'.json'))
        assert d['token']==r['token'] and d['group']==r['group'] and d['conditioning']['future_trajectory_steps']==40
    dump(REC/'inference.json',dict(**info,states=states))
finally:
    for p in procs:
        if p.poll() is None:p.terminate()
    for p in procs:p.wait()

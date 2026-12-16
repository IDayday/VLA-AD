"""Stream SGDrive blocks through the official full-reference NAVSIM v1 PDMS."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='1'
import time,sys,importlib.util,json,csv,sqlite3,fcntl,lzma,pickle,math,traceback
from pathlib import Path
from dataclasses import asdict
from datetime import datetime,timezone
from concurrent.futures import ProcessPoolExecutor,wait,FIRST_COMPLETED
import multiprocessing as mp
import numpy as np
from omegaconf import OmegaConf

ROOT=Path(__file__).resolve().parent
R=ROOT/'results'
BANK=ROOT/'pred'
D=ROOT.parents[1]/'qwen_drive_64_wta_20261128/data'
DB=D/'navtest_native_export/scenes.sqlite'
INDEX=D/'navtest_v1_metric_index.json'
BACKEND=Path(os.environ['V1_BACKEND'])
DEV=Path(os.environ['V1_DEVKIT'])
CFG=DEV/'navsim/planning/script/config/pdm_scoring/default_scoring_parameters.yaml'
ARMS=('il','rl','il_target','rl_target','il_medoid','rl_medoid')
N=12146
STARTS=range(0,N,8)
HOST=os.environ['EVAL_HOST']
def now():return datetime.now(timezone.utc).isoformat()
def check(cond,msg):
    if not cond:raise ValueError(msg)
def read(p):return json.loads(p.read_text())
def save(p,d):
    tmp=p.with_suffix(f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')
    tmp.replace(p)
def stamp(p):
    s=p.stat()
    return [s.st_size,s.st_mtime_ns]
def initialize():
    global data, tokens, logs, runtime, names
    check(__debug__ and os.uname().nodename==HOST and os.environ['EVAL_CGROUP_ID'] in Path('/proc/self/cgroup').read_text()
          and Path(os.environ['EVAL_NAMESPACE_FILE']).read_text().strip()==os.environ['EVAL_NAMESPACE'],'Unexpected host')
    check(Path(sys.executable).samefile(os.environ['V1_PYTHON']),'Use canonical Python')
    spec=importlib.util.spec_from_file_location('canonical',BACKEND)
    core=importlib.util.module_from_spec(spec);spec.loader.exec_module(core)
    config=OmegaConf.to_container(OmegaConf.load(CFG),resolve=True)
    runtime=core.runtime(str(DEV),config,8,.5)
    names=tuple(core.METRICS)
    import scipy,shapely,nuplan
    versions=dict(numpy=np.__version__,scipy=scipy.__version__,shapely=shapely.__version__)
    check(versions==dict(numpy='1.26.4',scipy='1.13.1',shapely='2.0.7'),'Numerical library mismatch')
    check(Path(nuplan.__file__).resolve().is_relative_to(Path(sys.prefix).resolve()),'Unexpected nuplan')
    spec=read(DB.parent/'summary.json')
    check(spec['status']=='passed' and spec['partition_counts']=={'evaluation':N}
          and spec['official_filter_parity']=='passed','Invalid Navtest export')
    with sqlite3.connect(f'file:{DB}?mode=ro',uri=True) as db:
        rows=db.execute('select token,log_name from scenes order by token').fetchall()
    index=read(INDEX)
    data={x['token']:x for x in index}
    tokens,logs=map(np.array,zip(*rows))
    check(len(data)==len(index)==len(rows)==len(set(tokens))==N and len(set(logs))==136
          and set(rows)=={(x['token'],x['log']) for x in index},'Different benchmark inventories')
    for x in index:
        p=Path(x['cache_path'])
        check(p.parent.name==x['token'] and p.parents[2].name==x['log'],'Cache path mismatch')
    files=[DB,INDEX,BACKEND,CFG,DEV/'navsim/evaluate/pdm_score.py',ROOT/'design.md',
           ROOT.parent/'weights/stage2_h20_171.ckpt',ROOT.parent/'weights/stage3_rl.ckpt']
    return dict(population=N,logs=136,variants=list(ARMS),versions=versions,python=sys.executable,
                nuplan=nuplan.__file__,devkit=str(DEV),official_config=config,metrics=list(names),
                sampling=dict(num_poses=8,interval_length=.5),protocol='SGDrive frozen predictions; one trajectory at a time against the full official reference',
                seed=42,design=(ROOT/'design.md').read_text(),sources={str(p):stamp(p) for p in files})

def bank(i):
    p=BANK/f'{i:05}.npz'
    sl=slice(i,i+8)
    n=len(tokens[sl])
    with np.load(p,allow_pickle=False) as z:
        check(z['tokens'].dtype.kind=='U' and np.array_equal(z['tokens'],tokens[sl]),f'{p}: token order')
        if 'logs' in z:check(np.array_equal(z['logs'],logs[sl]),f'{p}: log order')
        a=np.stack([z[k] for k in ARMS],axis=1)
        check(a.shape==(n,len(ARMS),8,3) and a.dtype==np.float32 and np.isfinite(a).all(),f'{p}: invalid poses')
        for j,k in enumerate(('il','rl')):
            if k+'_bank' not in z:continue
            pool=z[k+'_bank']
            check(pool.shape==(n,16,8,3) and np.array_equal(pool[:,0],a[:,j]),f'{p}: baseline mismatch')
            for c in (j+2,j+4):
                check((pool==a[:,c,None]).all((2,3)).any(1).all(),f'{p}: selection outside bank')
    return a

def evaluate(item,poses):
    sim,scorer,score,Trajectory,sampling=runtime
    raw=lzma.decompress(Path(item['cache_path']).read_bytes())
    values=np.empty((len(poses),len(names)),np.float64)
    for j,pose in enumerate(poses):
        # An independent cache object and reference normalization for every arm.
        cache=pickle.loads(raw)
        result=asdict(score(cache,Trajectory(pose.astype(np.float64),sampling),sim.proposal_sampling,sim,scorer))
        check(set(result)==set(names),'Unknown metric version')
        values[j]=[result[k] for k in names]
    valid(values)
    return values

def valid(v):
    check(np.isfinite(v).all() and (v>=-1e-7).all() and (v<=1+1e-7).all(),'Invalid official scores')

def record(i):return R/'records'/f'{i:05}.npz'
def read_block(i,poses):
    sl=slice(i,i+8)
    with np.load(record(i),allow_pickle=False) as z:
        check(np.array_equal(z['tokens'],tokens[sl]) and np.array_equal(z['logs'],logs[sl])
              and np.array_equal(z['arms'],ARMS) and np.array_equal(z['metrics'],names)
              and np.array_equal(z['poses'],poses),f'Changed block {i}')
        v=z['scores']
        check(v.shape==(len(poses),len(ARMS),len(names)),f'Wrong score shape {i}')
        valid(v)
        return v,float(z['cpu_seconds'])

def run_block(i):
    t=time.process_time()
    poses=bank(i)
    file=record(i)
    if not file.exists():
        sl=slice(i,i+8)
        values=np.stack([evaluate(data[token],x) for token,x in zip(tokens[sl],poses)])
        tmp=file.with_suffix(f'.{os.getpid()}.tmp')
        with tmp.open('xb') as f:
            np.savez(f,tokens=tokens[sl],logs=logs[sl],arms=ARMS,metrics=names,poses=poses,
                     scores=values,cpu_seconds=time.process_time()-t,pid=os.getpid())
        tmp.replace(file)
    return read_block(i,poses)

def merge():
    expected={f'{i:05}.npz' for i in STARTS}
    for d in (BANK,R/'records'):
        check({p.name for p in d.glob('*.npz')}==expected,'Block membership differs: '+str(d))
    pieces=[read_block(i,bank(i)) for i in STARTS]
    all_values=np.concatenate([v for v,_ in pieces])
    check(all_values.shape==(N,len(ARMS),len(names)),'Incomplete score tensor')
    summary={}
    for j,arm in enumerate(ARMS):
        out=R/arm;out.mkdir(exist_ok=True)
        v=all_values[:,j,:]
        tmp=out/'scenes.csv.tmp'
        with tmp.open('w',newline='') as f:
            w=csv.writer(f);w.writerow(['token','log','variant','status',*names])
            for t,l,row in zip(tokens,logs,v):w.writerow([t,l,arm,'ok',*row])
        tmp.replace(out/'scenes.csv')
        with (out/'scenes.csv').open() as f:rows=list(csv.DictReader(f))
        check(len(rows)==N and all((row['token'],row['log'],row['variant'],row['status'])==(t,l,arm,'ok')
              for row,t,l in zip(rows,tokens,logs)),'CSV inventory mismatch')
        readback=np.asarray([[float(row[k]) for k in names] for row in rows])
        check(np.array_equal(readback,v),'CSV metric mismatch')
        metrics={k:float(v[:,c].mean()) for c,k in enumerate(names)}
        summary[arm]=dict(valid=True,status='passed',failed=0,scenes=N,scenes_valid=N,logs=136,
                full_dataset=True,official_metrics=True,benchmark='navtest_v1',metrics=metrics,
                PDMS=metrics['score'],PDMS100=100*metrics['score'],zeros=int((v[:,names.index('score')]==0).sum()),
                records=str(out/'scenes.csv'))
        save(out/'VALIDATION.json',summary[arm])
    return summary,sum(t for _,t in pieces)

def stream():
    start=time.monotonic()
    identity=initialize()
    if (R/'identity.json').exists():check(read(R/'identity.json')==identity,'Scoring contract changed')
    else:save(R/'identity.json',identity)
    if (R/'COMPLETE.json').exists():
        check(merge()[0]==read(R/'COMPLETE.json')['summary'],'Completed result mismatch')
        print('Previously completed; validated without rescoring')
        return
    cpus=len(os.sched_getaffinity(0));load=os.getloadavg()[0]
    workers=min(48,max(1,int((cpus-load)*.65)))
    details=dict(pid=os.getpid(),host=HOST,workers=workers,cpus=cpus,initial_load=load,
                 utc=now(),argv=[sys.executable,*sys.argv],gpu_hours=0)
    save(R/f'launch_{os.getpid()}.json',details)
    done=set();pending={};left=set(STARTS);last=0;cpu=0
    def report(state):
        d=dict(state=state,completed_scenes=sum(min(8,N-i) for i in done),expected=N,pending_blocks=len(pending),
               remaining_blocks=len(left),cpu_seconds=cpu,elapsed=time.monotonic()-start,observed=now(),**details)
        save(R/'progress.json',d)
        print(json.dumps(d),flush=True)
    report('starting')
    with ProcessPoolExecutor(max_workers=workers,mp_context=mp.get_context('fork')) as pool:
        ready=[]
        while left or pending:
            if not ready and left and len(pending)<workers*2:
                ready=sorted((i for i in left if (BANK/f'{i:05}.npz').is_file()),reverse=True)
            while ready and len(pending)<workers*2:
                i=ready.pop();left.remove(i)
                pending[pool.submit(run_block,i)]=i
            if time.monotonic()-last>=5:
                report('scoring' if pending else 'waiting_for_predictions')
                last=time.monotonic()
            if pending:
                finished,_=wait(pending,timeout=2,return_when=FIRST_COMPLETED)
                for h in finished:
                    i=pending.pop(h)
                    try:_,cost=h.result()
                    except Exception:
                        save(R/f'failure_{i:05}_{os.getpid()}.json',dict(utc=now(),start=i,error=traceback.format_exc()))
                        raise
                    cpu+=cost;done.add(i)
            else:time.sleep(2)
    report('validating')
    summary,cost=merge()
    save(R/'COMPLETE.json',dict(valid=True,failed=0,scenes=N,logs=136,summary=summary,completed=now(),
         wall_seconds=time.monotonic()-start,cpu_seconds=cost,**details))
    report('complete')

if __name__=='__main__':
    (R/'records').mkdir(parents=True,exist_ok=True)
    with (R/'controller.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:stream()
        except BaseException:
            save(R/'progress.json',dict(state='failed',utc=now(),pid=os.getpid(),error=traceback.format_exc()))
            raise

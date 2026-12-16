"""Resumable CPU-only NAVSIM v1 SGDrive supervision. No fitting or test examples."""
from bind import *
import traceback,lzma,pickle,multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor,wait,FIRST_COMPLETED
os.environ['CUDA_VISIBLE_DEVICES']=''
for var in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[var]='1'
import numpy as np
import torch
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
sys.path.insert(0,str(D/'scripts'))
from intent_model import expand
from tools.qwen_drive_64.oracle import OfficialV1Oracle,COMPONENT_KEYS,NAVSIM_V1
from tools.qwen_drive_64.fast_independent_oracle import FastIndependentOracle
from tools.qwen_drive_64.nominal_pose_road_cache import nominal_corner_counts
import scipy,shapely,nuplan,navsim
from inspect import getsourcefile

DEST=ROOT/'labels'
K=25
W=35
KEYS=('official_total','official_components')
fast=FastIndependentOracle()
reference=OfficialV1Oracle()
def encoded(i):return TRAIN/'train'/f'{i:06}.pt'
def output(i):return DEST/f'{i:06}.npz'
def initialize():
    global rows
    host()
    assert Path(sys.executable).samefile(os.environ['V1_PYTHON'])
    assert expansion()==(ROOT/'expand_frozen.txt').read_text()
    src=read(ROOT/'sources.json')
    assert src['eligible']==N and NAVSIM_V1.samefile(src['official_source'])
    assert Path(navsim.__file__).resolve().is_relative_to(NAVSIM_V1.resolve())
    assert Path(nuplan.__file__).resolve().is_relative_to(Path(sys.prefix).resolve())
    assert (np.__version__,scipy.__version__,shapely.__version__)==('1.26.4','1.13.1','2.0.7')
    assert all(stat(p)==s for p,s in src['bindings'].items())
    assert COMPONENT_KEYS==('no_at_fault_collisions','drivable_area_compliance','driving_direction_compliance',
                            'time_to_collision_within_bound','ego_progress','comfort')
    with (ROOT/'inventory.jsonl').open() as f:rows=[json.loads(line) for line in f]
    assert len(rows)==N
    return dict(sources=src,components=COMPONENTS,official_keys=list(COMPONENT_KEYS),k=K,center=12,
                tag='SGDrive RL train warps with independent candidate vs full-reference v1 PDMS',
                candidate_trajectories='float32 [B,25,8,3]',official_total='float32 [B,25]',
                official_components='float32 [B,25,6]',corners='uint8 [B,25,8], nominal inside corner count, divide by 4',
                src_files={str(getsourcefile(x)):stat(getsourcefile(x)) for x in (OfficialV1Oracle,FastIndependentOracle,nominal_corner_counts)},
                encoding=str(TRAIN/'train'),header='start,tokens,logs,timestamps,components',
                shape='B=16, final B=8',training_seed=42,actual_training=False,
                torch=str(torch.__version__),python=sys.executable,checkpoint=str(D/'weights/stage3_rl.ckpt'))

@torch.inference_mode()
def candidates(i):
    path=encoded(i)
    f=torch.load(path,weights_only=True,mmap=True,map_location='cpu')
    meta=rows[i:i+16];n=len(meta)
    assert f['start']==i and f['tokens']==[r[0] for r in meta],i
    base=f['rl']
    assert base.shape==(n,8,3) and base.device.type=='cpu' and base.dtype==torch.float32
    x=expand(base).numpy()
    assert x.shape==(n,K,8,3) and x.dtype==np.float32 and np.isfinite(x).all()
    assert np.array_equal(x[:,12].view(np.uint32),base.numpy().view(np.uint32))
    return dict(start=np.int64(i),tokens=np.array(f['tokens']),logs=np.array([r[1] for r in meta]),
                timestamps=np.array([r[2] for r in meta],dtype=np.int64),components=np.array(COMPONENTS),
                candidate_trajectories=x)

def context(j):
    t,l,ts,p=rows[j]
    with lzma.open(p,'rb') as f:c=pickle.load(f)
    assert set(vars(c))=={'file_path','trajectory','ego_state','observation','centerline','route_lane_ids','drivable_area_map'},p
    assert c.ego_state.time_us==ts and c.trajectory is not None,(p,ts,c.ego_state.time_us)
    assert Path(c.file_path).parts[-4:]==(l,'unknown',t,'metric_cache.pkl'),(p,c.file_path)
    return c

def corners(c,x):
    # Source geometry routine has a fixed K=64 shape. Entries are independent:
    # repeat the final pose to meet that input axis, then keep exactly the first 25.
    a=np.pad(x,((0,64-K),(0,0),(0,0)),mode='edge')
    inside,ok=nominal_corner_counts(c,a)
    assert ok and np.array_equal(inside[K-1:],np.broadcast_to(inside[K-1],inside[K-1:].shape))
    return inside[:K].copy()

def labels(c,x):
    values=fast.score(c,x)
    assert values['score_mask'].all() and values['component_mask'].all()
    return dict(official_total=values['official_total'],official_components=values['official_components'],corners=corners(c,x))

def equivalence(j):
    i=j//16*16
    x=candidates(i)['candidate_trajectories'][j-i]
    t=time.monotonic()
    c=context(j);loaded=time.monotonic()
    a=labels(c,x);t1=time.monotonic()
    b=reference.score(context(j),x);t2=time.monotonic()
    err={k:float(np.max(np.abs(a[k]-b[k]))) for k in KEYS}
    assert all(np.array_equal(a[k],b[k]) for k in KEYS),(j,err)
    return dict(row=j,token=rows[j][0],log=rows[j][1],source=str(Path(rows[j][3]).parents[3]),
                max_absolute_errors=err,load_seconds=loaded-t,batched_and_corners_seconds=t1-loaded,serial_and_load_seconds=t2-t1,
                zero_candidates=int((a['official_total']==0).sum()),nonzero_candidates=int((a['official_total']>0).sum()))

def preflight(pool):
    available={int(p.stem) for p in (TRAIN/'train').glob('*.pt') if p.stem.isdigit()}
    candidates_by_root={}
    for i,(t,l,ts,p) in enumerate(rows):
        if i//16*16 in available:
            group=candidates_by_root.setdefault(str(Path(p).parents[3]),{})
            group.setdefault(l,i)
    assert set(candidates_by_root)==set(read(ROOT/'sources.json')['cache_roots'])
    samples=[]
    for group in candidates_by_root.values():
        ids=list(group.values())
        samples.extend([ids[j] for j in np.linspace(0,len(ids)-1,num=min(10,len(ids)),dtype=int)])
    result=list(pool.map(equivalence,samples))
    assert len({r['source'] for r in result})==3
    report=dict(state='passed',scenes=len(result),candidate_slots=len(result)*K,
                keys=['NC','DAC','DDC','TTC','progress','comfort','PDMS'],
                exact_float32_equality=True,reference='OfficialV1Oracle.score',optimized='FastIndependentOracle.score',
                utc=now(),rows=result)
    atomic(ROOT/'equivalence.json',report)
    print('Full-reference parity:',len(result)*K,flush=True)

def verify(i,source):
    with np.load(output(i),allow_pickle=False) as z:
        for k,x in source.items():
            assert np.array_equal(z[k],x) and z[k].dtype==x.dtype,(i,k)
        y,c,w=z['official_total'],z['official_components'],z['corners']
        cpu=float(z['cpu_seconds'])
    n=len(source['tokens'])
    assert y.shape==(n,K) and c.shape==(n,K,6) and w.shape==(n,K,8)
    assert y.dtype==c.dtype==np.float32 and w.dtype==np.uint8 and w.max()<=4
    assert np.isfinite(c).all() and c.min()>=0 and c.max()<=1
    assert np.isfinite(y).all() and y.min()>=0 and y.max()<=1
    nc,dac,ddc,ttc,progress,comfort=c.astype(np.float64).transpose(2,0,1)
    error=float(np.max(np.abs(nc*dac*(5*progress+5*ttc+2*comfort)/12-y)))
    assert error<=1e-7,(i,error)
    return n,cpu,error,float(y.sum(dtype=np.float64)),int((y==0).sum())

def run(i):
    source=candidates(i)
    path=output(i)
    if not path.exists():
        start=time.process_time()
        values=[labels(context(i+j),x) for j,x in enumerate(source['candidate_trajectories'])]
        payload={k:np.stack([v[k] for v in values]) for k in values[0]}
        tmp=path.with_suffix(f'.{os.getpid()}.tmp')
        with tmp.open('xb') as fp:
            np.savez(fp,**source,**payload,cpu_seconds=time.process_time()-start)
        tmp.replace(path)
    return verify(i,source)

def score_all():
    tic=time.monotonic()
    identity=initialize()
    if (ROOT/'identity.json').exists():assert read(ROOT/'identity.json')==identity
    else:atomic(ROOT/'identity.json',identity)
    if (ROOT/'COMPLETE.json').exists():print('Already complete',flush=True);return
    launch=dict(utc=now(),host=os.uname().nodename,workers=W,pid=os.getpid(),argv=[sys.executable,*sys.argv],
                gpus_used=0,load=os.getloadavg()[0],cpu_affinity=len(os.sched_getaffinity(0)))
    atomic(ROOT/f'launch_{os.getpid()}.json',launch)
    pending={};remaining=set(STARTS);done={};ready=[]
    tlast=0
    def report(phase):
        n=sum(a[0] for a in done.values())
        info=dict(state=phase,observed=now(),elapsed=time.monotonic()-tic,scenes=n,candidates=n*K,
                  expected_scenes=N,expected_candidates=N*K,completed_blocks=len(done),inflight=len(pending),missing_blocks=len(remaining),
                  cpu_seconds=sum(a[1] for a in done.values()),**launch)
        atomic(ROOT/'progress.json',info)
        print(phase,n,N,round(info['elapsed'],1),len(pending),flush=True)
        return info
    report('checking_reference')
    with ProcessPoolExecutor(max_workers=W,mp_context=mp.get_context('fork')) as pool:
        if not (ROOT/'equivalence.json').exists():preflight(pool)
        eq=read(ROOT/'equivalence.json')
        assert eq['state']=='passed' and eq['exact_float32_equality']
        while remaining or pending:
            if remaining and not ready and len(pending)<W*2:
                available={int(p.stem) for p in (TRAIN/'train').glob('*.pt') if p.stem.isdigit()}
                ready=sorted(remaining&available,reverse=True)
            while ready and len(pending)<2*W:
                i=ready.pop();remaining.remove(i)
                pending[pool.submit(run,i)]=i
            if time.monotonic()-tlast>10:
                report('scoring' if pending else 'waiting_for_training_encodings');tlast=time.monotonic()
            if not pending:
                assert not (TRAIN/'encoded.json').exists(),'Missing encoding despite upstream completion'
                time.sleep(5);continue
            finished,_=wait(pending,timeout=5,return_when=FIRST_COMPLETED)
            for h in finished:
                i=pending.pop(h)
                try:done[i]=h.result()
                except Exception:
                    atomic(ROOT/f'failure_{i:06}_{os.getpid()}.json',dict(utc=now(),block=i,error=traceback.format_exc()))
                    raise
        report('validating')
        assert set(done)==set(STARTS)
        assert {p.name for p in DEST.glob('*.npz')}=={output(i).name for i in STARTS}
        for i,proof in zip(STARTS,pool.map(audit,STARTS,chunksize=4)):
            assert proof==done[i],i
    final=report('validated')
    assert final['scenes']==N and final['candidates']==N*K
    assert all(stat(p)==s for p,s in identity['sources']['bindings'].items())
    result=final|dict(state='complete',valid=True,failed=0,components=COMPONENTS,logs=1192,eligible=N,
         valid_scores=N*K,valid_complete_labels=N*K,corner_supervision_steps=N*K*8,
         max_component_reconstruction_error=max(x[2] for x in done.values()),
         mean_candidate_pdms=sum(x[3] for x in done.values())/(N*K),zero_candidates=sum(x[4] for x in done.values()),
         label_bank=str(DEST),equivalence=str(ROOT/'equivalence.json'),deployment=False)
    atomic(ROOT/'COMPLETE.json',result);atomic(ROOT/'progress.json',result)
    print(result,flush=True)

def audit(i):return verify(i,candidates(i))
if __name__=='__main__':
    DEST.mkdir(exist_ok=True)
    with (ROOT/'controller.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:score_all()
        except BaseException:
            atomic(ROOT/'progress.json',dict(utc=now(),state='failed',pid=os.getpid(),error=traceback.format_exc()))
            raise

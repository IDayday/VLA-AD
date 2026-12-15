"""Batch22 private state, explicit original-data boundary, and measured cost helpers."""
from pathlib import Path
import datetime,hashlib,json,os,sys,time,uuid
ROOT=Path(__file__).resolve().parents[1];PARENT=ROOT.parent;W=PARENT.parent
B16=W/'1106-il_v2_core_ablations_batch16';NV=W/'1102-navsim_v2_epdms_evaluation'
GROUPS=['B22-OPT-SFT-NAT','B22-OPT-SFT-BAL'];SEED=20261027

def stamp():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def read(p):
    for k in range(8):
        try:return json.loads(Path(p).read_text())
        except (OSError,json.JSONDecodeError):
            if k==7:raise
            time.sleep(min(4,.2*2**k))
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):h.update(b)
    return h.hexdigest()
def ref(p):return dict(path=str(Path(p).resolve()),sha256=sha(p))
def save(p,d,replace=False):
    p=Path(p).resolve();assert p.is_relative_to(ROOT);p.parent.mkdir(parents=True,exist_ok=True)
    q=p.with_name(p.name+'.'+uuid.uuid4().hex+'.tmp');q.write_text(json.dumps(d,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    if replace:os.replace(q,p)
    else:os.link(q,p);q.unlink()
def setup(label,kind='legacy'):
    sys.dont_write_bytecode=True;sys.path.insert(0,str(B16/'frozen/train_v1'))
    import b13_common
    b13_common.TASKROOT=ROOT;b13_common.environment('b22/'+label,kind)
    sys.path.insert(0,str(PARENT/'code'));sys.path.insert(0,str(PARENT/'frozen/counters'));sys.path.insert(0,str(ROOT/'code'))
def progress(n,total,phase):
    if os.getenv('COMPUTE_POOL_RUN_DIR'):
        sys.path.insert(0,'/mnt/workspace/compute-pool');from poollib.monitor import progress as publish
        publish(int(n),int(total),phase)
def npz(p,**arrays):
    import numpy as np
    p=Path(p).resolve();assert p.is_relative_to(ROOT);p.parent.mkdir(parents=True,exist_ok=True)
    q=p.with_name(p.name+'.'+uuid.uuid4().hex+'.tmp')
    with q.open('xb') as f:np.savez(f,**arrays)
    os.link(q,p);q.unlink();return ref(p)

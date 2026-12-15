"""Private, resumable native IL/GRPO comparison; no environment mutation."""
from pathlib import Path
import os,sys,json,hashlib,datetime,uuid,time
ROOT=Path(__file__).resolve().parents[1]
B16=ROOT.parent; W=B16.parent; B13=W/'1102-repair_framework_consolidation_batch13'
NV=W/'1102-navsim_v2_epdms_evaluation'; IL=NV/'il_baseline'; SEED=20261027
def read(p):
    for j in range(8):
        try:return json.loads(Path(p).read_text())
        except OSError:
            if j==7:raise
            time.sleep(min(3,.2*2**j))
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):h.update(b)
    return h.hexdigest()
def ref(p):return dict(path=str(Path(p).resolve()),sha256=sha(p))
def save(p,value,replace=False):
    p=Path(p);assert p.resolve().is_relative_to(ROOT.resolve());p.parent.mkdir(parents=True,exist_ok=True)
    q=p.with_name(p.name+'.'+uuid.uuid4().hex+'.tmp');q.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    if replace:os.replace(q,p)
    else:os.link(q,p);q.unlink()
def setup(label,kind='legacy'):
    sys.dont_write_bytecode=True;sys.path.insert(0,str(B16/'frozen/train_v1'))
    import b13_common
    b13_common.TASKROOT=ROOT;b13_common.environment(label,kind)
    sys.path.insert(0,str(ROOT/'code'))
def progress(done,total,phase):
    if os.getenv('COMPUTE_POOL_RUN_DIR'):
        sys.path.insert(0,'/mnt/workspace/compute-pool');from poollib.monitor import progress as emit
        emit(done,total,phase)
def atomic_npy(path,value):
    import numpy as np
    path=Path(path);assert path.resolve().is_relative_to(ROOT.resolve()) and not path.exists();path.parent.mkdir(parents=True,exist_ok=True)
    q=path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp')
    with q.open('wb') as f:np.save(f,value)
    os.link(q,path);q.unlink();return ref(path)

"""Private batch16 VLM comparison outputs; shared assets remain read-only."""
from pathlib import Path
import os,sys,json,time,uuid,hashlib,datetime
ROOT=next(p for p in Path(__file__).resolve().parents if p.name=='stage2_vlm_posttraining_distillation_v1');B16=ROOT.parent;W=B16.parent
NATIVE=B16/'stage2_native_posttraining_v1';B13=W/'1102-repair_framework_consolidation_batch13'
NV=W/'1102-navsim_v2_epdms_evaluation';IL=NV/'il_baseline';SEED=20261027
GROUP='b16_vlm_posttraining_distillation_v1'
def read(p):
    for i in range(8):
        try:return json.loads(Path(p).read_text())
        except (OSError,json.JSONDecodeError):
            if i==7:raise
            time.sleep(min(3.,.2*2**i))
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for v in iter(lambda:f.read(8<<20),b''):h.update(v)
    return h.hexdigest()
def ref(p):return dict(path=str(Path(p).resolve()),sha256=sha(p))
def stamp():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def save(p,d,replace=False):
    p=Path(p);assert p.resolve().is_relative_to(ROOT.resolve()),p
    p.parent.mkdir(parents=True,exist_ok=True);q=p.with_name(p.name+'.'+uuid.uuid4().hex+'.tmp')
    q.write_text(json.dumps(d,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    if replace:os.replace(q,p)
    else:os.link(q,p);q.unlink()
def atomic_npy(p,v):
    import numpy as np
    p=Path(p);assert p.resolve().is_relative_to(ROOT.resolve()) and not p.exists()
    p.parent.mkdir(parents=True,exist_ok=True);q=p.with_name(p.name+'.'+uuid.uuid4().hex+'.tmp')
    with q.open('wb') as f:np.save(f,v)
    os.link(q,p);q.unlink();return ref(p)
def setup(label,kind='legacy'):
    sys.dont_write_bytecode=True;sys.path.insert(0,str(B16/'frozen/train_v1'))
    import b13_common
    import socket
    b13_common.TASKROOT=ROOT;b13_common.environment('vp/'+socket.gethostname()+'/'+str(os.getpid())+'/'+label,kind)
    sys.path.insert(0,str(Path(__file__).resolve().parent))
def progress(done,total,phase):
    if os.getenv('COMPUTE_POOL_RUN_DIR'):
        sys.path.insert(0,'/mnt/workspace/compute-pool')
        from poollib.monitor import progress as emit
        emit(done,total,phase)
def digest(module):
    import torch
    h=hashlib.sha256()
    for k,v in module.state_dict().items():h.update(k.encode());h.update(v.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes())
    return h.hexdigest()
def seed(token,n=0):return int(hashlib.sha256(f'{token}|20261008|{n}'.encode()).hexdigest()[:8],16)

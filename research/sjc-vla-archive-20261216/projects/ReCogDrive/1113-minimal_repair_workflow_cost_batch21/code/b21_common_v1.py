"""Batch21 isolated files, cost boundaries, and accepted shared-pool submission."""
from pathlib import Path
import datetime, hashlib, json, os, sys, time, uuid
ROOT=Path(__file__).resolve().parents[1]
W=ROOT.parent
B13=W/'1102-repair_framework_consolidation_batch13'
B16=W/'1106-il_v2_core_ablations_batch16'
NV=W/'1102-navsim_v2_epdms_evaluation'
REPRO=W/'1106-il_v2_k32_cross_benchmark_evaluation/reproduction_v1'
POOL=Path('/mnt/workspace/compute-pool/pools/main')
GROUP='b21_minimal_repair_workflow_cost_v1'
sys.dont_write_bytecode=True
def stamp():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def read(path):
    for attempt in range(8):
        try:return json.loads(Path(path).read_text())
        except (OSError,json.JSONDecodeError):
            if attempt==7:raise
            time.sleep(min(3.,.2*2**attempt))
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(8<<20),b''):h.update(block)
    return h.hexdigest()
def ref(path):return dict(path=str(Path(path).resolve()),sha256=sha(path))
def save(path,value,replace=False):
    path=Path(path).resolve();assert path.is_relative_to(ROOT)
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp')
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    if replace:os.replace(tmp,path)
    else:os.link(tmp,path);tmp.unlink()
def progress(done,total,phase):
    if os.getenv('COMPUTE_POOL_RUN_DIR'):
        sys.path.insert(0,'/mnt/workspace/compute-pool')
        from poollib.monitor import progress as emit
        emit(done,total,phase)
def setup(label,kind='legacy'):
    sys.path.insert(0,str(B16/'frozen/train_v1'))
    import b13_common
    b13_common.TASKROOT=ROOT
    b13_common.environment('b21/'+label,kind)
    sys.path.insert(0,str(ROOT/'code'))

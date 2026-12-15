"""Pure upstream Base measurement; stage-two model and timings remain frozen."""
from pathlib import Path
import datetime,hashlib,json,os,sys,time,uuid
ROOT=Path(__file__).resolve().parents[1]
B21=ROOT.parent;W=B21.parent
B16=W/'1106-il_v2_core_ablations_batch16'
X=W/'1106-il_v2_k32_cross_benchmark_evaluation'
S2=B21/'stage2_inference_cost_v1'
CPT=B16/'stage2_core_posttraining_long_budget_v1'
POOL=Path('/mnt/workspace/compute-pool/pools/main')
GROUP='b21_s3_official_base_optimization_v1'
sys.dont_write_bytecode=True

def stamp():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def read(p):return json.loads(Path(p).read_text())
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
def ref(p):p=Path(p).resolve();return dict(path=str(p),sha256=sha(p))
def save(p,v,replace=False):
 p=Path(p).resolve();assert p.is_relative_to(ROOT);p.parent.mkdir(parents=True,exist_ok=True)
 t=p.with_name(p.name+'.'+uuid.uuid4().hex+'.tmp');t.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
 if replace:os.replace(t,p)
 else:os.link(t,p);t.unlink()
def setup(label):
 sys.path[:0]=[str(B16/'frozen/train_v1'),str(X/'frozen/performance_v1'),str(X/'code'),str(B16/'code'),str(W/'1101-repair_selection_integration_batch11/code'),str(S2/'code'),str(ROOT/'code')]
 import b13_common
 b13_common.TASKROOT=ROOT;b13_common.environment('official_base/'+str(os.getpid())+'/'+label,'legacy')
 sys.path.insert(0,str(ROOT/'code'))
def progress(done,total,phase):
 if os.getenv('COMPUTE_POOL_RUN_DIR'):
  sys.path.insert(0,'/mnt/workspace/compute-pool')
  from poollib.monitor import progress as emit
  emit(done,total,phase)


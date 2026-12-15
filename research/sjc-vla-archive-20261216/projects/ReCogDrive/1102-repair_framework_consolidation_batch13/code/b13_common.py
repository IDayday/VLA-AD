"""Batch13 private outputs and immutable shared-queue submissions."""
from pathlib import Path
import os,sys,json,time,uuid,hashlib,datetime,errno,subprocess
ROOT=next(p for p in Path(__file__).resolve().parents if p.name=='1102-repair_framework_consolidation_batch13')
W=ROOT.parent;NV=W/'1102-navsim_v2_epdms_evaluation';IL=NV/'il_baseline';V2=NV/'vendor/navsim_v2'
B1=W/'1016-rl_representation_analysis';B2=W/'1018-representation_repair_batch2'
POOL=W/'1021-representation_distillation_batch4/stage2_local_distillation/resources/shared_pool_v2'
RUN=ROOT/'stage4_v2';sys.dont_write_bytecode=True
def stamp():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def retry(fn):
 for k in range(8):
  try:return fn()
  except OSError as e:
   if e.errno not in (errno.EIO,errno.ESTALE,errno.EAGAIN,errno.ETIMEDOUT) or k==7:raise
   time.sleep(min(4.,.2*2**k))
def read(p):return retry(lambda:json.loads(Path(p).read_text()))
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
def ref(p):return dict(path=str(Path(p).resolve()),sha256=sha(p))
def atomic(p,d,exclusive=False):
 p=Path(p).resolve();assert p.is_relative_to(ROOT) or p.parent==POOL/'tasks',p
 p.parent.mkdir(parents=True,exist_ok=True);q=p.with_name(p.name+'.'+uuid.uuid4().hex+'.tmp')
 try:
  retry(lambda:q.write_text(json.dumps(d,ensure_ascii=False,indent=2,allow_nan=False)+'\n'))
  retry(lambda:os.link(q,p)) if exclusive else retry(lambda:os.replace(q,p))
 finally:
  if q.exists():q.unlink()
def npz(p,**values):
 import numpy as np
 p=Path(p).resolve();assert p.is_relative_to(ROOT) and not p.exists();p.parent.mkdir(parents=True,exist_ok=True);q=p.with_name(p.name+'.'+uuid.uuid4().hex+'.tmp')
 try:
  with q.open('wb') as f:np.savez(f,**values)
  os.link(q,p)
 finally:
  if q.exists():q.unlink()
 return ref(p)
def seed(token,n=0):return int(hashlib.sha256(f'{token}|20261008|{n}'.encode()).hexdigest()[:8],16)
def environment(label,kind='legacy'):
 for key in ['HF_HOME','HF_MODULES_CACHE','TRANSFORMERS_CACHE','TORCH_HOME','XDG_CACHE_HOME','MPLCONFIGDIR','NUMBA_CACHE_DIR','TORCHINDUCTOR_CACHE_DIR','TRITON_CACHE_DIR','TORCH_EXTENSIONS_DIR','TMPDIR']:
  p=ROOT/'runtime'/label/key.lower();p.mkdir(parents=True,exist_ok=True);os.environ[key]=str(p)
 import tempfile;tempfile.tempdir=os.environ['TMPDIR']
 for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[k]='1'
 os.environ.update(PYTHONDONTWRITEBYTECODE='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false',NUPLAN_MAPS_ROOT='/mnt/data/navsim/maps',NUPLAN_MAP_VERSION='nuplan-maps-v1.0',NAVSIM_EXP_ROOT=str(ROOT/'runtime/exp'),OPENSCENE_DATA_ROOT='/mnt/data/navsim')
 if kind=='legacy':
  sys.path[:0]=[str(NV/'frozen_code/r031'),str(W/'1101-repair_selection_integration_batch11/frozen_code/r099'),str(W/'1031-latent_selection_bottleneck_batch10/frozen_code/r048'),str(W/'1028-drivor_trajectory_selection_batch8/stage2/frozen_code/r022'),str(B1/'code/upstream'),str(B1/'deps'),str(B1/'code'),str(B2/'code')]
  import common;common.compatibility()
 elif kind=='drivor':
  dr=Path('/mnt/yehr_workspace/DrivoR');sys.path[:0]=[str(dr),str(dr/'nuplan-devkit'),str(W/'1028-drivor_trajectory_selection_batch8/stage2/frozen_code/r022')]
 else:
  assert kind=='v2';sys.path[:0]=[str(V2),str(NV/'frozen_code/r031'),'/mnt/yehr_workspace/DrivoR/nuplan-devkit'];os.environ['NAVSIM_DEVKIT_ROOT']=str(V2)
def check_code():
 task=os.getenv('RECOG_POOL_TASK')
 if task:
  for p,h in read(POOL/'tasks'/(task+'.json')).get('code_dependencies',{}).items():assert sha(p)==h,p
def freeze(version):
 import shutil
 out=ROOT/'frozen_code'/version;out.mkdir(parents=True,exist_ok=False)
 for p in (ROOT/'code').glob('*.py'):compile(p.read_text(),str(p),'exec');shutil.copy2(p,out/p.name)
 shutil.copy2(ROOT/'PLAN.md',out/'PLAN_SNAPSHOT.md');return out
def submit(ident,script,args=(),gpu=0,cpu=16,needs=(),priority=100):
 assert ident.startswith('b13_');script=Path(script).resolve();assert script.is_relative_to(ROOT)
 allowed=read(W/'1102-single_front_repair_advancement_batch12/resources/POOL_EFFECTIVE.json')['allowed_pods']
 d=dict(schema=1,id=ident,kind='compute',script=str(script),script_sha256=sha(script),arguments=list(map(str,args)),cwd=str(W),resources=dict(gpu_count=gpu,cpu_count=cpu),requires=list(needs),priority=priority,allowed_pods=allowed,clear_distributed_environment=True,environment=dict(PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1'),scientific_batch=13,source_plan=ref(script.parent/'PLAN_SNAPSHOT.md'),code_dependencies={str(p):sha(p) for p in script.parent.glob('*.py')})
 atomic(ROOT/'resources/tasks'/(ident+'.json'),d,True);atomic(POOL/'tasks'/(ident+'.json'),d,True);return ident
def need(path,status):return dict(path=str(path),status=status)

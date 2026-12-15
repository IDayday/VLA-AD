"""Task-private IO and immutable shared-queue submissions; no model imports."""
from __future__ import annotations
from pathlib import Path
import datetime as dt,errno,hashlib,json,os,sys,time,uuid
ROOT=Path(__file__).resolve().parents[1];WORK=ROOT.parent
B6=WORK/'1026-route_token_batch6';B7=WORK/'1027-route_information_diagnosis_batch7'
B5=WORK/'1024-representation_distillation_diagnosis_batch5';SIX=B5/'stage2/offline_library/full_six_evaluation'
DR=ROOT/'upstream/DrivoR'
S2=WORK/'1021-representation_distillation_batch4/stage2_local_distillation'
POOL=S2/'resources/shared_pool_v2'
OFFICIAL=DR/'model_weight/drivor_Nav1_25epochs.pth'
B8=WORK/'1028-drivor_trajectory_selection_batch8'
LIBS=['D_C8_original','D_C8_double'];sys.dont_write_bytecode=True
def stamp():return dt.datetime.now(dt.timezone.utc).isoformat()
def retry(fn):
 for j in range(8):
  try:return fn()
  except OSError as e:
   if e.errno not in [errno.ESTALE,errno.EIO,errno.ETIMEDOUT,errno.EAGAIN] or j==7:raise
   time.sleep(min(.2*2**j,4))
def read(p):return retry(lambda:json.loads(Path(p).read_text()))
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
def ref(p):return dict(path=str(Path(p).absolute()),sha256=sha(p))
def digest(v):return hashlib.sha256(json.dumps(v,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def atomic(p,v,exclusive=False):
 p=Path(p).absolute();assert p.is_relative_to(ROOT) or p.parent==POOL/'tasks',p
 p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+'.'+uuid.uuid4().hex+'.tmp')
 try:
  tmp.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
  if exclusive:os.link(tmp,p)
  else:os.replace(tmp,p)
 finally:
  if tmp.exists():tmp.unlink()
def setup(name,threads=1,drivor=False):
 r=ROOT/'runtime'/name
 for key in ['HF_HOME','HF_MODULES_CACHE','TRANSFORMERS_CACHE','TORCH_HOME','XDG_CACHE_HOME','MPLCONFIGDIR','NUMBA_CACHE_DIR','TORCHINDUCTOR_CACHE_DIR','TRITON_CACHE_DIR','TORCH_EXTENSIONS_DIR','TMPDIR']:
  p=r/key.lower();p.mkdir(parents=True,exist_ok=True);os.environ[key]=str(p)
 for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[k]=str(threads)
 os.environ.update(PYTHONDONTWRITEBYTECODE='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false',NUPLAN_MAPS_ROOT='/mnt/data/navsim/maps',NUPLAN_MAP_VERSION='nuplan-maps-v1.0')
 if drivor:sys.path[:0]=[str(DR),str(DR/'nuplan-devkit')]
def save_npz(p,**arrays):
 import numpy as np
 p=Path(p);assert p.is_relative_to(ROOT) and not p.exists();p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+'.'+uuid.uuid4().hex+'.tmp')
 with tmp.open('wb') as f:np.savez(f,**arrays)
 os.link(tmp,p);tmp.unlink();return ref(p)
def npy(p,a):
 import numpy as np
 p=Path(p);assert p.is_relative_to(ROOT) and not p.exists();p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('xb') as f:np.save(f,a)
 return ref(p)
def enqueue(ident,script,args=(),gpus=0,cpus=4,requires=(),priority=50,pods=None):
 script=Path(script).resolve();assert script.is_relative_to(ROOT) and script.is_file()
 allowed=read(B7/'resources/EXCLUDED_NODES.json')['allowed_pods'];assert not pods or set(pods)<=set(allowed)
 v=dict(schema=1,id='dr1_'+ident,kind='inference' if gpus else 'engineering',script=str(script),script_sha256=sha(script),arguments=list(map(str,args)),cwd=str(WORK),resources=dict(gpu_count=gpus,cpu_count=cpus),priority=priority,requires=list(requires),allowed_pods=pods or allowed,clear_distributed_environment=True,environment=dict(PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',TOKENIZERS_PARALLELISM='false'),source_plan=ref(ROOT/'PLAN.md'),scientific_batch="drivor_batch1")
 p=POOL/'tasks'/(v['id']+'.json');atomic(p,v,True);atomic(ROOT/'resources/tasks'/p.name,v,True);return ref(p)
def record(key,**kw):
 p=ROOT/'decisions'/(key+'.json');atomic(p,dict(time=stamp(),key=key,**kw),True)
def status(s,**kw):atomic(ROOT/'STATUS.json',dict(status=s,time=stamp(),automatic_release=False,**kw))

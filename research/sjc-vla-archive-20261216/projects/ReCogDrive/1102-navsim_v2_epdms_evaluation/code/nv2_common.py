from pathlib import Path
import os,sys,json,time,errno,uuid,hashlib,datetime,subprocess
ROOT=next(p for p in Path(__file__).resolve().parents if p.name=='1102-navsim_v2_epdms_evaluation')
W=ROOT.parent;B12=W/'1102-single_front_repair_advancement_batch12';B8=W/'1028-drivor_trajectory_selection_batch8';S8=B8/'stage2'
POOL=W/'1021-representation_distillation_batch4/stage2_local_distillation/resources/shared_pool_v2'
V2=ROOT/'vendor/navsim_v2';sys.dont_write_bytecode=True
def stamp():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def retry(fn):
 for k in range(8):
  try:return fn()
  except OSError as e:
   if e.errno not in [errno.EIO,errno.ESTALE,errno.EAGAIN,errno.ETIMEDOUT] or k==7:raise
   time.sleep(min(4.,.2*2**k))
def read(p):return retry(lambda:json.loads(Path(p).read_text()))
def sha(p):
 def run():
  h=hashlib.sha256()
  with Path(p).open('rb') as f:
   for b in iter(lambda:f.read(8<<20),b''):h.update(b)
  return h.hexdigest()
 return retry(run)
def ref(p):return dict(path=str(Path(p).resolve()),sha256=sha(p))
def atomic(p,d,exclusive=False):
 p=Path(p).resolve();assert p.is_relative_to(ROOT) or p.is_relative_to(POOL),p;p.parent.mkdir(parents=True,exist_ok=True);q=p.with_name(p.name+'.'+uuid.uuid4().hex+'.tmp')
 try:
  retry(lambda:q.write_text(json.dumps(d,ensure_ascii=False,indent=2,allow_nan=False)+'\n'))
  retry(lambda:os.link(q,p)) if exclusive else retry(lambda:os.replace(q,p))
 finally:
  if q.exists():q.unlink()
def setup(label):
 for key in ['HF_HOME','HF_MODULES_CACHE','TRANSFORMERS_CACHE','TORCH_HOME','XDG_CACHE_HOME','MPLCONFIGDIR','NUMBA_CACHE_DIR','TORCHINDUCTOR_CACHE_DIR','TRITON_CACHE_DIR','TORCH_EXTENSIONS_DIR','TMPDIR']:
  p=ROOT/'runtime'/label/key.lower();p.mkdir(parents=True,exist_ok=True);os.environ[key]=str(p)
 for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[k]='1'
 os.environ.update(PYTHONDONTWRITEBYTECODE='1',NUPLAN_MAPS_ROOT='/mnt/data/navsim/maps',NUPLAN_MAP_VERSION='nuplan-maps-v1.0',NAVSIM_EXP_ROOT=str(ROOT/'runtime/exp'),NAVSIM_DEVKIT_ROOT=str(V2),OPENSCENE_DATA_ROOT='/mnt/data/navsim')
 sys.path[:0]=[str(V2),'/mnt/yehr_workspace/DrivoR/nuplan-devkit']
 # CPFS can briefly reject SQLite/GDAL reads under multi-process map loading.
 # Retry only I/O failures in this private process; never change map contents,
 # geometry engine, public packages, or the metric implementation.
 import geopandas as gpd
 if not getattr(gpd.read_file,'_nv2_io_retry',False):
  original=gpd.read_file
  def guarded(*args,**kwargs):
   for attempt in range(8):
    try:return original(*args,**kwargs)
    except Exception as error:
     message=str(error).lower()
     if not any(x in message for x in ['disk i/o error','stale file handle','input/output error']) or attempt==7:raise
     print('NV2_TRANSIENT_MAP_READ_RETRY',attempt+1,type(error).__name__,flush=True);time.sleep(min(4.,.25*2**attempt))
  guarded._nv2_io_retry=True;gpd.read_file=guarded
def sampling():
 from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
 return TrajectorySampling(num_poses=40,interval_length=.1)
def scoring():
 from navsim.planning.simulation.planner.pdm_planner.scoring.pdm_scorer import PDMScorer,PDMScorerConfig
 from navsim.planning.simulation.planner.pdm_planner.simulation.pdm_simulator import PDMSimulator
 from navsim.traffic_agents_policies.log_replay_traffic_agents import LogReplayTrafficAgents
 from omegaconf import OmegaConf
 cfg=OmegaConf.to_container(OmegaConf.load(V2/'navsim/planning/script/config/pdm_scoring/scorer/pdm_scorer.yaml').config,resolve=True);cfg={k:v for k,v in cfg.items() if not k.startswith('_')}
 assert isinstance(cfg['stopped_speed_threshold'],float) and cfg['stopped_speed_threshold']==.005
 return PDMSimulator(sampling()),PDMScorer(sampling(),PDMScorerConfig(**cfg)),LogReplayTrafficAgents(sampling())
def check_code():
 task=os.getenv('RECOG_POOL_TASK')
 if task:
  for p,h in read(POOL/'tasks'/(task+'.json')).get('code_dependencies',{}).items():assert sha(p)==h,p
def freeze(version):
 import shutil
 out=ROOT/'frozen_code'/version;out.mkdir(parents=True,exist_ok=False)
 for p in (ROOT/'code').glob('*.py'):compile(p.read_text(),str(p),'exec');shutil.copy2(p,out/p.name)
 shutil.copy2(ROOT/'PLAN.md',out/'PLAN_SNAPSHOT.md');return out
def submit(ident,script,args=(),gpu=0,cpu=64,needs=(),priority=-10000):
 assert ident.startswith('nv2_');script=Path(script).resolve();allowed=read(B12/'resources/POOL_EFFECTIVE.json')['allowed_pods']
 d=dict(schema=1,id=ident,kind='compute',script=str(script),script_sha256=sha(script),arguments=list(map(str,args)),cwd=str(W),resources=dict(gpu_count=gpu,cpu_count=cpu),requires=list(needs),priority=priority,allowed_pods=allowed,clear_distributed_environment=True,environment=dict(PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1'),scientific_batch='NAVSIM_V2_INDEPENDENT',source_plan=ref(script.parent/'PLAN_SNAPSHOT.md'),code_dependencies={str(p):sha(p) for p in script.parent.glob('*.py')})
 atomic(ROOT/'resources/tasks'/(ident+'.json'),d,True);atomic(POOL/'tasks'/(ident+'.json'),d,True);return ident

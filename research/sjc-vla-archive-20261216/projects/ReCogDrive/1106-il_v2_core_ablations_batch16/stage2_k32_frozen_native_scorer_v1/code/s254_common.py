from pathlib import Path
import os,sys,json,time,hashlib,datetime,uuid
ROOT=Path(__file__).resolve().parents[1];B16=ROOT.parent;W=B16.parent
sys.path.insert(0,'/mnt/workspace/compute-pool')
from poollib.common import read,atomic,stamp
CONFIG=W/'1106-il_v2_k32_cross_benchmark_evaluation/configs/K32_L1_S20261027_R2.json'

def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for block in iter(lambda:f.read(8<<20),b''):h.update(block)
 return h.hexdigest()
def ref(p):return dict(path=str(Path(p).resolve()),sha256=sha(p))
def npz(p,**data):
 import numpy as np
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);assert not p.exists();tmp=p.with_name(p.name+'.'+uuid.uuid4().hex+'.tmp')
 with tmp.open('wb') as f:np.savez(f,**data)
 os.link(tmp,p);tmp.unlink();return ref(p)
def sources():
 cfg=read(CONFIG);base=read(B16/'resources/NEW_BASELINE.json');workflow=Path(cfg['workflow_root']);name=cfg['name']
 pred=read(workflow/'predictions'/name/'formal/COMPLETE.json')
 e0=workflow/'scorers'/name/'formal/epoch0/weights.pt'
 return cfg,base,pred,e0

def environment(label):
 sys.path.insert(0,str(B16/'frozen/train_v1'))
 import b13_common
 b13_common.TASKROOT=ROOT;b13_common.environment(label,'drivor')
 return b13_common

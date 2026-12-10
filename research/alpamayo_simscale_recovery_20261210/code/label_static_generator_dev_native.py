#!/usr/bin/env python3
"""Re-score fresh candidates from both generators in matched recovery contexts."""
import argparse,hashlib,json,lzma,pickle,sys,time,traceback,warnings
from pathlib import Path
import numpy as np
sys.path.insert(0,'/mnt/project/navhard-recovery-research-20261124T170555Z/repos/navsim')
sys.path.insert(1,'/mnt/project/navhard-recovery-research-20261124T170555Z/repos/ChainFlow-VLA/nuplan-devkit')
sys.path.insert(2,'/mnt/project/DriveVLA-M0')
from tools.qwen_drive_64.v2_training_oracle import OfficialV2TrainingOracle
warnings.filterwarnings('ignore',message='invalid value encountered in cast',category=RuntimeWarning,module='nuplan.common.maps.nuplan_map.utils')
R=Path(__file__).resolve().parent;O=R/'paired_recovery_20261208/systematic_recovery_method/paired_static_generator_pilot'
p=argparse.ArgumentParser();p.add_argument('--shard',type=int,required=True);p.add_argument('--shards',type=int,required=True);p.add_argument('--limit',type=int,default=0);a=p.parse_args()
if a.shards<1 or not 0<=a.shard<a.shards or a.limit<0:raise ValueError('invalid shards')
audit=json.loads((O/'dev_context_audit.json').read_text());rep=json.loads((O/'candidate_dev/report.json').read_text())
if audit['state']!='passed' or len(audit['items'])!=29 or rep['state']!='passed' or rep['pairs']!=29:raise ValueError('inputs incomplete')
rows=audit['items'];rows=rows[:a.limit] if a.limit else rows;rows=rows[a.shard::a.shards]
dest=O/('native_dev_smoke' if a.limit else 'native_dev_labels');dest.mkdir(exist_ok=True)
for name in ('control','static_local'):(dest/name).mkdir(exist_ok=True)
oracle=OfficialV2TrainingOracle(O,memoize_human_reference=False,memoize_native_geometries=True,split='navtrain');done=[];failed=[];start=time.time();report=dest/f'report_{a.shard:02d}.json'
def state(status):
 x={'state':status,'shard':a.shard,'shards':a.shards,'expected':len(rows),'done':len(done),'errors':failed,'seconds':time.time()-start,'tokens':done}
 t=report.with_suffix('.tmp');t.write_text(json.dumps(x,indent=2)+'\n');t.replace(report)
state('running')
for row in rows:
 try:
  tok=row['token'];blob=Path(row['context_path']).read_bytes()
  if hashlib.sha256(blob).hexdigest()!=row['context_sha256']:raise ValueError('context hash changed')
  ctx=pickle.loads(lzma.decompress(blob))
  for name in ('control','static_local'):
   path=dest/name/f'{tok}.npz'
   if path.exists():raise ValueError('refuse preexisting output')
   with np.load(O/'candidate_dev'/name/f'{tok}.npz',allow_pickle=False) as z:
    traj=z['trajectories'].copy();sha=hashlib.sha256(np.ascontiguousarray(traj,dtype=np.float64).tobytes()).hexdigest()
    if str(z['token'].item())!=tok or str(z['candidate_sha256'].item())!=sha:raise ValueError('candidate hash')
   v=oracle.score(ctx,traj)
   if v['v2_single_frame_total'].shape!=(64,) or v['v2_component_values'].shape!=(64,8) or not v['v2_component_mask'].all():raise ValueError('incomplete score')
   tmp=path.with_suffix('.tmp.npz');np.savez_compressed(tmp,token=np.asarray(tok),candidate_sha256=np.asarray(sha),**v);tmp.replace(path)
  done.append(tok)
 except Exception as e:failed.append({'token':row['token'],'error':repr(e),'trace':traceback.format_exc()[-1200:]})
 state('running')
state('passed' if len(done)==len(rows) and not failed else 'failed')
if failed:raise SystemExit(1)

#!/usr/bin/env python3
"""Score every generated candidate using the recovery reactive V2 context."""
import argparse,hashlib,json,lzma,pickle,sys,time,traceback,warnings
from pathlib import Path
import numpy as np
sys.path.insert(0,'/mnt/project/navhard-recovery-research-20261124T170555Z/repos/navsim')
sys.path.insert(1,'/mnt/project/navhard-recovery-research-20261124T170555Z/repos/ChainFlow-VLA/nuplan-devkit')
sys.path.insert(2,'/mnt/project/DriveVLA-M0')
from tools.qwen_drive_64.v2_training_oracle import OfficialV2TrainingOracle
warnings.filterwarnings('ignore',message='invalid value encountered in cast',category=RuntimeWarning,module='nuplan.common.maps.nuplan_map.utils')
R=Path(__file__).parent;p=argparse.ArgumentParser();p.add_argument('--candidates',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--manifest',type=Path,default=R/'training_manifest.json');p.add_argument('--contexts',type=Path,default=R/'recovery_metrics/contexts');p.add_argument('--contexts-by-round',action='store_true');p.add_argument('--population',choices=['recovery_train','recovery_dev'],default='recovery_train');p.add_argument('--shard-index',type=int,required=True);p.add_argument('--shard-count',type=int,required=True);p.add_argument('--limit',type=int);a=p.parse_args()
rows=json.loads(a.manifest.read_text())[a.population];rows=rows[:a.limit] if a.limit else rows;rows=rows[a.shard_index::a.shard_count];a.output.mkdir(parents=True,exist_ok=True);status={'state':'running','expected':len(rows),'done':0,'failed':[],'shard':a.shard_index,'labels_per_scene':64,'ec_pair_available':False,'population_limit':a.limit};report=a.output/f'report_{a.shard_index:03d}.json'
oracle=OfficialV2TrainingOracle(R,memoize_human_reference=False,memoize_native_geometries=True,split='navtrain');start=time.time()
for row in rows:
 t=row['token'];dest=a.output/(t+'.npz')
 try:
  if not dest.exists():
   with np.load(a.candidates/(t+'.npz'),allow_pickle=False) as z:assert str(z['token'].item())==t;traj=z['trajectories']
   context_dir=a.contexts/f"round{row['recovery_round']}"/'contexts' if a.contexts_by_round else a.contexts
   with lzma.open(context_dir/(t+'.pkl.xz'),'rb') as f:context=pickle.load(f)
   labels=oracle.score(context,traj)
   assert labels['v2_single_frame_total'].shape==(64,) and labels['v2_component_values'].shape==(64,8)
   checksum=hashlib.sha256(np.ascontiguousarray(traj,dtype=np.float64).tobytes()).hexdigest()
   tmp=dest.with_suffix('.tmp.npz');np.savez_compressed(tmp,token=np.asarray(t),candidate_sha256=np.asarray(checksum),**labels);tmp.replace(dest)
  status['done']+=1
 except Exception as e:status['failed'].append({'token':t,'error':repr(e),'traceback':traceback.format_exc()})
 if (status['done']+len(status['failed']))%4==0:status['seconds']=time.time()-start;report.write_text(json.dumps(status,indent=2)+'\n')
status['state']='passed' if status['done']==len(rows) and not status['failed'] else 'completed_with_failures';status['seconds']=time.time()-start;report.write_text(json.dumps(status,indent=2)+'\n')

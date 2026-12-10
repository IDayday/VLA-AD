#!/usr/bin/env python3
"""Validate heldout recovery contexts and reproduce previously scored candidates."""
import hashlib,json,lzma,pickle,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,'/mnt/project/navhard-recovery-research-20261124T170555Z/repos/navsim')
sys.path.insert(1,'/mnt/project/navhard-recovery-research-20261124T170555Z/repos/ChainFlow-VLA/nuplan-devkit')
sys.path.insert(2,'/mnt/project/DriveVLA-M0')
from navsim.common.enums import SceneFrameType
from tools.qwen_drive_64.v2_training_oracle import OfficialV2TrainingOracle

R=Path(__file__).resolve().parent;P=R/'paired_recovery_20261208';B=P/'systematic_recovery_method';O=B/'paired_static_generator_pilot';bank=B/'paired_quality_expansion'
rows=json.loads((O/'dev_pairs.json').read_text())['pairs'];m={x['recovery_previous']:x for x in json.loads((B/'paired_real_recovery_temporal_audit/large_temporal_candidate_manifest.json').read_text())['items']}
oracle=OfficialV2TrainingOracle(O,memoize_human_reference=False,memoize_native_geometries=True,split='navtrain');items=[];probes=[]
for row in rows:
 r=row['synthetic'];token=r['token'];path=R/'full_recovery_contexts_v2'/f"round{r['recovery_round']}"/'contexts'/f'{token}.pkl.xz';blob=path.read_bytes();ctx=pickle.loads(lzma.decompress(blob))
 with open(m[token]['recovery_log_path'],'rb') as f:raw=pickle.load(f)
 if (raw[3]['token']!=token or ctx.scene_type!=SceneFrameType.SYNTHETIC or not ctx.log_name.startswith(r['source_log']+'-')
     or ctx.ego_state.time_point.time_us!=raw[3]['timestamp'] or ctx.human_trajectory is not None):raise ValueError('context provenance mismatch '+token)
 items.append({'token':token,'source_log':r['source_log'],'context_path':str(path),'context_sha256':hashlib.sha256(blob).hexdigest(),'timepoint':int(raw[3]['timestamp']),'recovery_round':r['recovery_round']})
 old=bank/'candidates'/f'{token}.npz';lab=bank/'labels'/f'{token}.npz'
 if old.exists() and lab.exists():
  with np.load(old,allow_pickle=False) as c,np.load(lab,allow_pickle=False) as z:
   traj=c['trajectories'].copy();sha=hashlib.sha256(np.ascontiguousarray(traj,dtype=np.float64).tobytes()).hexdigest()
   if str(c['token'].item())!=token or str(z['token'].item())!=token or str(z['candidate_sha256'].item())!=sha:raise ValueError('old candidate identity')
   fresh=oracle.score(ctx,traj);err=max(float(np.max(np.abs(fresh[k]-z[k]))) for k in ('v2_single_frame_total','v2_component_values'))
   if err>1e-6:raise ValueError('old candidate label mismatch '+token+' '+str(err))
   probes.append({'token':token,'candidate_sha256':sha,'max_difference':err})
if len(items)!=29 or len(probes)!=3:raise ValueError(f'unexpected population {len(items)}, probes {len(probes)}')
out={'state':'passed','states':len(items),'old_candidate_reference_probes':probes,'items':items,
     'scope':'recovery synthetic single-frame contexts; 3 x 64 historical labels independently re-scored; no extended comfort or closed-loop evidence'}
(O/'dev_context_audit.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps({k:v for k,v in out.items() if k!='items'},indent=2))

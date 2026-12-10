#!/usr/bin/env python3
"""Export native fixed-G candidates and exactly aligned hidden queries."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np,torch
from torch.nn.attention import SDPBackend,sdpa_kernel
from tools.qwen_drive_64.inference import FrozenPlanner
from tools.qwen_drive_64.training_data import INPUT_KEYS
R=Path(__file__).resolve().parent;J=R/'paired_recovery_20261208/systematic_recovery_method/joint_paired_quality_pilot';B=J/'fixed_g_scorer_bank'
p=argparse.ArgumentParser();p.add_argument('--shard',type=int,required=True);p.add_argument('--shards',type=int,required=True);p.add_argument('--limit',type=int,default=0);a=p.parse_args()
if not 0<=a.shard<a.shards or a.limit<0:raise ValueError('invalid shard')
rows=json.loads((B/'manifest.json').read_text())['recovery_train'];rows=rows[:a.limit] if a.limit else rows;rows=rows[a.shard::a.shards]
out=B/('prediction_smoke' if a.limit else 'predictions');out.mkdir(exist_ok=True)
for d in ('candidates','queries_aligned','scores'):(out/d).mkdir(exist_ok=True)
ck=J/'control/checkpoint.pt';h=hashlib.sha256()
with ck.open('rb') as f:
 for block in iter(lambda:f.read(4*1024*1024),b''):h.update(block)
cksha=h.hexdigest();torch.set_num_threads(2);planner=FrozenPlanner(ck,'cuda');done=0;checks=0
for off in range(0,len(rows),4):
 group=rows[off:off+4];features=[]
 for row in group:
  t=row['token'];root=Path(row['feature_root']);f=torch.load(root/'prefix'/f'{t}.pt',map_location='cpu',weights_only=False);d=torch.load(root/'dense'/f'{t}.pt',map_location='cpu',weights_only=False)
  if f['token']!=t or d['token']!=t:raise ValueError('feature identity mismatch')
  f['dense_prefix']=d['dense_prefix'];features.append(f)
 batch={k:torch.stack([x[k] for x in features]).cuda(non_blocking=True) for k in INPUT_KEYS+('dense_prefix',)}
 with torch.inference_mode(),sdpa_kernel(SDPBackend.MATH),torch.autocast('cuda',dtype=torch.bfloat16):
  gen=planner.model.generate(batch);traj=gen['trajectories'].float().cpu().numpy();hidden=gen['generator_hidden'].cpu();batch['generator_hidden']=gen['generator_hidden'];scores=planner.model.score_trajectories(batch,gen['trajectories'])['scores'].float().cpu().numpy()
 if traj.shape!=(len(group),64,8,3) or hidden.shape[:2]!=(len(group),64) or scores.shape!=(len(group),64) or not np.isfinite(traj).all() or not np.isfinite(scores).all():raise ValueError('invalid outputs')
 if off==0:
  canonical=planner.predict_features(features)
  if not np.array_equal(canonical['trajectories'],traj) or not np.array_equal(canonical['scores'],scores):raise ValueError('canonical inference mismatch')
  checks+=1
 for i,row in enumerate(group):
  t=row['token'];digest=hashlib.sha256(np.ascontiguousarray(traj[i],dtype=np.float64).tobytes()).hexdigest()
  for folder,vals in (('candidates',{'trajectories':traj[i],'checkpoint_sha256':np.asarray(cksha)}),('scores',{'candidate_sha256':np.asarray(digest),'scores':scores[i],'selected_index':np.asarray(int(scores[i].argmax()))})):
   dest=out/folder/f'{t}.npz';tmp=dest.with_suffix('.tmp.npz');np.savez_compressed(tmp,token=np.asarray(t),**vals);tmp.replace(dest)
  dest=out/'queries_aligned'/f'{t}.pt';tmp=dest.with_suffix('.tmp');torch.save({'token':t,'candidate_sha256':digest,'generator_sha256':cksha,'max_trajectory_delta':0.,'generator_hidden':hidden[i]},tmp);tmp.replace(dest);done+=1
report={'state':'passed','done':done,'expected':len(rows),'checkpoint_sha256':cksha,'canonical_batch_checks':checks,'shard':a.shard}
(out/f'report_{a.shard:02d}.json').write_text(json.dumps(report,indent=2)+'\n')
if done!=len(rows) or (rows and checks!=1):raise ValueError('incomplete predictions')

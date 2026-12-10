#!/usr/bin/env python3
"""Predict native candidates on the frozen source-log-isolated recovery dev set."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np,torch
from tools.qwen_drive_64.inference import FrozenPlanner
R=Path(__file__).resolve().parent;P=R/'paired_recovery_20261208';J=R/'joint60k_online'
O=J/'milestone_3000/recovery_dev96';M=R/'joint134k_trust45_online/milestones/target_0500/dev_candidates_probe/matched_96/manifest.json';CK=J/'milestone_3000/checkpoint.pt'
p=argparse.ArgumentParser();p.add_argument('--shard',type=int,required=True);p.add_argument('--shards',type=int,default=8);p.add_argument('--manifest',type=Path,required=True);p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();M=a.manifest;CK=a.checkpoint;O=a.output;O.mkdir(parents=True,exist_ok=True)
rows=json.loads(M.read_text())['recovery_dev'][a.shard::a.shards];torch.set_num_threads(2);planner=FrozenPlanner(CK,'cuda');(O/'candidates').mkdir(parents=True,exist_ok=True);(O/'scores').mkdir(parents=True,exist_ok=True)
for off in range(0,len(rows),4):
    group=rows[off:off+4];features=[]
    for row in group:
        t=row['token'];root=Path(row['feature_root']);f=torch.load(root/'prefix'/f'{t}.pt',map_location='cpu',weights_only=False);d=torch.load(root/'dense'/f'{t}.pt',map_location='cpu',weights_only=False)
        if f['token']!=t or d['token']!=t:raise ValueError('feature identity mismatch')
        f['dense_prefix']=d['dense_prefix'];features.append(f)
    result=planner.predict_features(features)
    for i,row in enumerate(group):
        t=row['token'];traj=result['trajectories'][i];scores=result['scores'][i];idx=int(result['selected_index'][i])
        if traj.shape!=(64,8,3) or scores.shape!=(64,) or idx!=int(scores.argmax()) or not np.isfinite(traj).all() or not np.isfinite(scores).all():raise ValueError('bad model prediction')
        sha=hashlib.sha256(np.ascontiguousarray(traj,dtype=np.float64).tobytes()).hexdigest()
        for folder,values in (('candidates',{'trajectories':traj}),('scores',{'candidate_sha256':np.asarray(sha),'scores':scores,'selected_index':np.asarray(idx)})):
            dest=O/folder/f'{t}.npz';tmp=dest.with_suffix('.tmp.npz');np.savez_compressed(tmp,token=np.asarray(t),**values);tmp.replace(dest)
(O/f'prediction_{a.shard:02d}.json').write_text(json.dumps({'state':'passed','done':len(rows),'checkpoint':str(CK)})+'\n')

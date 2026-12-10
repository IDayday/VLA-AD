#!/usr/bin/env python3
"""Evaluate paired static generator pilot without treating imitation as safety."""
import argparse,json
from pathlib import Path
import numpy as np
import torch
from torch.nn.attention import SDPBackend,sdpa_kernel
from tools.qwen_drive_64.inference import FrozenPlanner
from paired_static_local_loss import paired_static_local_loss

R=Path(__file__).resolve().parent;P=R/'paired_recovery_20261208';O=P/'systematic_recovery_method/paired_static_generator_pilot'
ap=argparse.ArgumentParser();ap.add_argument('--limit',type=int,default=0);a=ap.parse_args();torch.set_num_threads(2)
for n,w in (('control',0.),('static_local',.1)):
 status=json.loads((O/n/'status.json').read_text());audit=json.loads((O/f'{n}_audit.json').read_text());run=json.loads((O/n/'run.json').read_text())
 if status['updates']!=128 or status['state']!='smoke_complete' or audit.get('state')!='passed' or audit.get('unexpected') or run['static_weight']!=w:raise ValueError('train or isolation gate')
train=json.loads((O/'train_pairs.json').read_text())['pairs'];dev=json.loads((O/'dev_pairs.json').read_text())['pairs']
if len(train)!=108 or len(dev)!=29 or {x['real']['source_log'] for x in train}&{x['real']['source_log'] for x in dev}:raise ValueError('source isolation')
rows=dev[:a.limit] if a.limit else dev
paths={'source':P/'real_replay_safety/source_checkpoint.pt','control':O/'control/checkpoint.pt','static_local':O/'static_local/checkpoint.pt'}
models={n:FrozenPlanner(path,'cuda') for n,path in paths.items()}
heads={}
for n in ('control','static_local'):
 st=torch.load(O/n/'resume.pt',map_location='cpu',weights_only=False)['static_projector'];h=torch.nn.Sequential(torch.nn.LayerNorm(512),torch.nn.Linear(512,128,bias=False));h.load_state_dict(st);heads[n]=h.cuda().eval()
def feature(row):
 root=Path(row['feature_root']);token=row['token'];f=torch.load(root/'prefix'/f'{token}.pt',map_location='cpu',weights_only=False);d=torch.load(root/'dense'/f'{token}.pt',map_location='cpu',weights_only=False)
 if f['token']!=token or d['token']!=token:raise ValueError('feature identity')
 f['dense_prefix']=d['dense_prefix'];return f
records=[]
for row in rows:
 features=[feature(row['synthetic']),feature(row['real'])];gt=[np.asarray(row['synthetic']['target']),np.asarray(row['real']['target'])]
 idx=torch.tensor([row['static_correspondences']],dtype=torch.long,device='cuda');mask=torch.ones(idx.shape[:2],dtype=torch.bool,device='cuda');out={}
 for name,planner in models.items():
  pred=planner.predict_features(features);traj=pred['trajectories'];scores=pred['scores']
  if traj.shape!=(2,64,8,3) or scores.shape!=(2,64) or not(np.isfinite(traj).all() and np.isfinite(scores).all()):raise ValueError('invalid prediction')
  values={}
  for i,side in enumerate(('recovery','real')):
   error=np.linalg.norm(traj[i,:,:,:2]-gt[i][None,:,:2],axis=-1);ade=error.mean(-1);winner=int(ade.argmin());selected=int(scores[i].argmax())
   endpoints=traj[i,:,-1,:2];mean=endpoints.mean(0);spread=np.linalg.norm(endpoints-mean,axis=-1).mean()
   values.update({side+'_min_ade':float(ade[winner]),side+'_winner_fde':float(error[winner,-1]),side+'_selected_ade':float(ade[selected]),side+'_endpoint_spread':float(spread)})
  core=planner.model.base.base;dense=torch.stack([f['dense_prefix'] for f in features]).cuda()
  with torch.inference_mode(),sdpa_kernel(SDPBackend.MATH),torch.autocast('cuda',dtype=torch.bfloat16):
   memory=core.generator_visual_scene(dense,core.dense_camera.expand(2,-1),core.dense_time.expand(2,-1),core.dense_xy.expand(2,-1,-1))
   # Same frozen readout compares representations; own readout also tests the trained auxiliary head.
   common_loss,common_acc=paired_static_local_loss(memory,idx,mask,heads['control'])
   own_loss,own_acc=paired_static_local_loss(memory,idx,mask,heads[name if name in heads else 'control'])
  values.update(common_readout_accuracy=float(common_acc),own_readout_accuracy=float(own_acc),common_readout_loss=float(common_loss),own_readout_loss=float(own_loss));out[name]=values
 records.append({'source_log':row['real']['source_log'],'recovery_token':row['synthetic']['token'],'correspondences':len(row['static_correspondences']),'models':out})
if len(records)!=len(rows) or len({r['source_log'] for r in records})!=len(records):raise ValueError('dev coverage')
summ={};n=len(records);rng=np.random.default_rng(42);draw=rng.integers(0,n,(5000,n))
for field in records[0]['models']['control']:
 v={name:np.asarray([r['models'][name][field] for r in records]) for name in models};delta=v['static_local']-v['control'];boot=delta[draw].mean(1)
 summ[field]={**{name:float(x.mean()) for name,x in v.items()},'static_minus_control':float(delta.mean()),'source_log_bootstrap95':np.quantile(boot,[.025,.975]).tolist()}
result={'state':'passed','smoke':bool(a.limit),'pairs':n,'source_logs':len({r['source_log'] for r in records}),'metrics':summ,
        'scope':'29 pair-dev logs excluded from this pilot gradients; source checkpoint may have seen logs, nominal correspondence ignores visibility; minADE/FDE use recorded experts and are not safety, native score or NavHard'}
stem='dev_smoke' if a.limit else 'dev';(O/f'{stem}_summary.json').write_text(json.dumps(result,indent=2)+'\n');(O/f'{stem}_records.json').write_text(json.dumps(records,indent=2)+'\n')
print(json.dumps(result,indent=2))

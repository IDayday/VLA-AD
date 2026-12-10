#!/usr/bin/env python3
"""Source-log-held-out paired dev metrics for the component delta pilot."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
import torch
from torch.nn.attention import SDPBackend,sdpa_kernel
from tools.qwen_drive_64.inference import FrozenPlanner
from tools.qwen_drive_64.training_data import INPUT_KEYS

R=Path(__file__).resolve().parent;P=R/'paired_recovery_20261208';B=P/'systematic_recovery_method';D=B/'paired_component_delta_pilot'
ap=argparse.ArgumentParser();ap.add_argument('--limit',type=int,default=0);args=ap.parse_args()
inv=json.loads((B/'paired_quality_expansion/combined_inventory.json').read_text())
for name in ('control','component_delta'):
 audit=json.loads((D/f'{name}_audit.json').read_text());run=json.loads((D/name/'run.json').read_text());end=json.loads((D/name/'status.json').read_text())
 if audit.get('state')!='passed' or audit.get('unexpected') or audit.get('training_on_evaluation') is not False or not run.get('pair_dev_logs_excluded_from_all_gradient_pools') or end.get('updates')!=128:raise ValueError('training/audit gate')
 if run['component_delta_weight']!=(0 if name=='control' else .5) or run['quality_delta_weight']!=.5:raise ValueError('condition mismatch')
paths={'source':B/'matched_ordinary_scorer/evaluation/step_0128/checkpoint.pt','control':D/'control/checkpoint.pt','component_delta':D/'component_delta/checkpoint.pt'}
torch.set_num_threads(2);models={n:FrozenPlanner(p,'cuda').model.eval() for n,p in paths.items()}
rows=[x for x in inv['items'] if x['split']=='pair_dev' and any(d<2 for d in x['matching_ade_m'])]
if len(rows)!=135:raise ValueError('unexpected dev population')
if args.limit:rows=rows[:args.limit]
names=('collision','drivable','direction','traffic_light','progress','ttc','lane','history_comfort');records=[]
for row in rows:
 pred={};truth={};components={}
 for side in ('real','recovery'):
  tok=row[side+'_token'];obj=row[side+'_row'];root=P/'real_replay_safety/candidates_native' if side=='real' else Path(row['recovery_bank']);labroot=P/'real_replay_safety' if side=='real' else root
  with np.load(root/'candidates'/f'{tok}.npz',allow_pickle=False) as c,np.load(labroot/'labels'/f'{tok}.npz',allow_pickle=False) as z:
   traj=c['trajectories'].copy();sha=hashlib.sha256(np.ascontiguousarray(traj,dtype=np.float64).tobytes()).hexdigest()
   if str(c['token'].item())!=tok or str(z['token'].item())!=tok or str(z['candidate_sha256'].item())!=sha or sha!=row[side+'_candidate_sha256'] or not z['v2_component_mask'].all():raise ValueError('candidate identity')
   truth[side]=z['v2_single_frame_total'].copy();components[side]=z['v2_component_values'].copy()
  q=torch.load(root/'queries_aligned'/f'{tok}.pt',map_location='cpu',weights_only=False);fr=Path(obj['feature_root']);f=torch.load(fr/'prefix'/f'{tok}.pt',map_location='cpu',weights_only=False);d=torch.load(fr/'dense'/f'{tok}.pt',map_location='cpu',weights_only=False)
  if q['token']!=tok or q['candidate_sha256']!=sha or f['token']!=tok or d['token']!=tok or q['max_trajectory_delta']!=0:raise ValueError('query identity')
  batch={**{k:f[k] for k in INPUT_KEYS},'dense_prefix':d['dense_prefix'],'generator_hidden':q['generator_hidden']};batch={k:v.unsqueeze(0).cuda() for k,v in batch.items()};t=torch.from_numpy(traj).unsqueeze(0).cuda();pred[side]={}
  with torch.inference_mode(),sdpa_kernel(SDPBackend.MATH),torch.autocast('cuda',dtype=torch.bfloat16):
   for n,model in models.items():
    out=model.score_trajectories(batch,t);pred[side][n]={'q':out['v2_single_logits'].float().sigmoid()[0].cpu().numpy(),'comp':out['v2_component_logits'].float().sigmoid()[0].cpu().numpy(),'selected':int(out['scores'].argmax(-1).item())}
 idx=np.asarray(row['recovery_to_real_index'],int);mask=np.asarray(row['matching_ade_m'])<2;target=components['recovery'][mask]-components['real'][idx[mask]];qtarget=truth['recovery'][mask]-truth['real'][idx[mask]];metrics={}
 for n in models:
  error=pred['recovery'][n]['comp'][mask]-pred['real'][n]['comp'][idx[mask]]-target
  qerr=pred['recovery'][n]['q'][mask]-pred['real'][n]['q'][idx[mask]]-qtarget
  changed=np.abs(target)>.1;denom=changed.sum(0)
  m={'component_delta_mae':float(np.abs(error).mean()),'total_delta_mae':float(np.abs(qerr).mean())}
  for j,name in enumerate(names):
   m[name+'_delta_mae']=float(np.abs(error[:,j]).mean());m[name+'_changed_delta_mae']=float(np.abs(error[:,j])[changed[:,j]].mean()) if denom[j] else None
  for side in ('real','recovery'):
   i=pred[side][n]['selected'];m[side+'_selected_quality']=float(truth[side][i]);m[side+'_selected_five_gates']=bool((components[side][i,(0,1,2,3,5)]>=.999).all());m[side+'_selected_index']=i
  metrics[n]=m
 records.append({'source_log':row['source_log'],'recovery_token':row['recovery_token'],'matches':int(mask.sum()),'models':metrics})
if len(records)!=len(rows):raise ValueError('coverage mismatch')
logs,ids=np.unique([x['source_log'] for x in records],return_inverse=True);summary={};rng=np.random.default_rng(42)
for field in records[0]['models']['control']:
 if field.endswith('_selected_index'):continue
 valid=[i for i,x in enumerate(records) if x['models']['control'][field] is not None and x['models']['component_delta'][field] is not None]
 if not valid:
  summary[field]={'states':0,'source_logs':0,'unavailable':'no changed-label examples in evaluated sample'}
  continue
 subids=ids[valid];sublogs=np.unique(subids);remap={k:i for i,k in enumerate(sublogs)};subids=np.array([remap[k] for k in subids]);cnt=np.bincount(subids)
 vals={n:np.asarray([records[i]['models'][n][field] for i in valid],float) for n in models};diff=vals['component_delta']-vals['control'];sums=np.bincount(subids,weights=diff)
 draw=rng.integers(0,len(sublogs),(5000,len(sublogs)));boot=sums[draw].sum(1)/cnt[draw].sum(1)
 summary[field]={'states':len(valid),'source_logs':len(sublogs),**{n:float(v.mean()) for n,v in vals.items()},'component_minus_control':float(diff.mean()),'source_log_bootstrap95':np.quantile(boot,[.025,.975]).tolist()}
out={'state':'passed','smoke':bool(args.limit),'states':len(records),'source_logs':len(logs),'metrics':summary,'scope':'pair-dev held out from this training, earlier pretraining exposure unknown; independently scored single-frame labels and geometrically similar nonidentical actions, not closed-loop or NavHard'}
stem='paired_dev_smoke' if args.limit else 'paired_dev';(D/f'{stem}_summary.json').write_text(json.dumps(out,indent=2)+'\n');(D/f'{stem}_records.json').write_text(json.dumps(records,indent=2)+'\n')
print(json.dumps({'state':out['state'],'smoke':out['smoke'],'states':len(records),'source_logs':len(logs),'main_metrics':{k:summary[k] for k in ('component_delta_mae','total_delta_mae','recovery_selected_quality','real_selected_quality','recovery_selected_five_gates')}},indent=2))

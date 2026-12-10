#!/usr/bin/env python3
"""Compare actual scoring decisions on 512 recovery dev states."""
import json
from pathlib import Path
import numpy as np
R=Path(__file__).resolve().parent;P=R/'paired_recovery_20261208';B=P/'systematic_recovery_method';D=P/'scorer_scale_4710/dev_diagnostics';O=B/'paired_component_delta_pilot/dev512_quality_retry1';rows=json.loads((D/'manifest.json').read_text())['recovery_dev'];records=[]
for row in rows:
 t=row['token'];pred={}
 with np.load(D/'labels'/f'{t}.npz',allow_pickle=False) as z:
  q=z['v2_single_frame_total'].copy();comp=z['v2_component_values'].copy();sha=str(z['candidate_sha256'].item());safe=(comp[:,(0,1,2,3,5)]>=.999).all(-1)
  if q.shape!=(64,) or comp.shape!=(64,8) or not z['v2_component_mask'].all():raise ValueError('label shape')
  for name in ('control','component_delta'):
   with np.load(O/name/'model'/f'{t}.npz',allow_pickle=False) as p:
    scores=p['scores'];i=int(p['selected_index'].item())
    if str(p['token'].item())!=t or str(p['candidate_sha256'].item())!=sha or i!=scores.argmax():raise ValueError('candidate identity')
    pred[name]={'selected_q':float(q[i]),'safe':float(safe[i]),'missed_good':float(q.max()>=.8 and q[i]<.8),'missed_safe':float(safe.any() and not safe[i]),'index':i}
 records.append({'source_log':row['source_log'],'oracle_q':float(q.max()),'models':pred})
if len(records)!=512 or len({x['token'] for x in rows})!=512:raise ValueError('coverage')
logs,ids=np.unique([x['source_log'] for x in records],return_inverse=True);cnt=np.bincount(ids);draw=np.random.default_rng(42).integers(0,len(logs),(5000,len(logs)));res={}
for f in ('selected_q','safe','missed_good','missed_safe'):
 a=np.array([r['models']['control'][f] for r in records]);b=np.array([r['models']['component_delta'][f] for r in records]);diff=b-a;sums=np.bincount(ids,weights=diff);boot=sums[draw].sum(1)/cnt[draw].sum(1)
 res[f]={'control':float(a.mean()),'component_delta':float(b.mean()),'difference':float(diff.mean()),'log_bootstrap95':np.quantile(boot,[.025,.975]).tolist()}
out={'state':'passed','states':512,'source_logs':len(logs),'oracle_q':float(np.mean([x['oracle_q'] for x in records])),'changed_selection':sum(x['models']['control']['index']!=x['models']['component_delta']['index'] for x in records),'metrics':res,'scope':'Recovery development states, source logs checked against all this run training pools, earlier source-pretraining exposure unknown; same 64 candidates and native single-frame labels, 0.8 threshold illustrative, no EC or closed-loop.'}
(O/'summary.json').write_text(json.dumps(out,indent=2)+'\n');(O/'records.json').write_text(json.dumps(records,indent=2)+'\n');print(json.dumps(out,indent=2))

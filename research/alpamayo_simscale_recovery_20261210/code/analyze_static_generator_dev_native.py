#!/usr/bin/env python3
"""Compare separately simulated new generator candidates on held-out recovery."""
import hashlib,json
from pathlib import Path
import numpy as np
R=Path(__file__).resolve().parent;O=R/'paired_recovery_20261208/systematic_recovery_method/paired_static_generator_pilot'
audit=json.loads((O/'dev_context_audit.json').read_text());report=json.loads((O/'candidate_dev/report.json').read_text());rows=json.loads((O/'dev_pairs.json').read_text())['pairs']
if audit['state']!='passed' or report['state']!='passed' or report['pairs']!=29:raise ValueError('missing candidate/context audit')
records=[]
for r in rows:
 tok=r['synthetic']['token'];v={}
 for name in ('control','static_local'):
  with np.load(O/'candidate_dev'/name/f'{tok}.npz',allow_pickle=False) as c,np.load(O/'native_dev_labels'/name/f'{tok}.npz',allow_pickle=False) as z:
   t=c['trajectories'].copy();sha=hashlib.sha256(np.ascontiguousarray(t,dtype=np.float64).tobytes()).hexdigest();idx=int(c['selected_index'].item())
   if str(c['token'].item())!=tok or str(z['token'].item())!=tok or str(c['candidate_sha256'].item())!=sha or str(z['candidate_sha256'].item())!=sha or idx!=int(c['scores'].argmax()):raise ValueError('candidate/label mismatch')
   q=z['v2_single_frame_total'];comp=z['v2_component_values'];weights=z['v2_weighted_metric_weights'];values=z['v2_weighted_metrics'];prod=z['v2_multiplicative_product'];mask=z['v2_component_mask']
   if q.shape!=(64,) or comp.shape!=(64,8) or not mask.all() or not np.allclose(14*q,prod*(values[:,:4]*weights[:,:4]).sum(-1),atol=2e-5,rtol=0):raise ValueError('invalid score decomposition')
   safe=(comp[:,(0,1,2,3,5)]>=.999).all(-1)
   v[name]={'selected_q':float(q[idx]),'oracle_q':float(q.max()),'selected_five_gates':bool(safe[idx]),'any_safe_candidate':bool(safe.any()),'selected_index':idx}
 records.append({'token':tok,'source_log':r['synthetic']['source_log'],'models':v})
if len(records)!=29 or len({r['source_log'] for r in records})!=29:raise ValueError('dev coverage')
rng=np.random.default_rng(42);draw=rng.integers(0,len(records),(5000,len(records)));metrics={}
for field in ('selected_q','oracle_q','selected_five_gates','any_safe_candidate'):
 a=np.array([r['models']['control'][field] for r in records],float);b=np.array([r['models']['static_local'][field] for r in records],float);d=b-a
 metrics[field]={'control':float(a.mean()),'static_local':float(b.mean()),'difference':float(d.mean()),'source_log_bootstrap95':np.quantile(d[draw].mean(1),[.025,.975]).tolist()}
out={'state':'passed','states':len(records),'source_logs':29,'metrics':metrics,'scope':'independently generated and native single-frame re-scored recovery candidates; paired same logged scene, not full NavHard or two-stage EC; development pretraining exposure unknown'}
(O/'native_dev_summary.json').write_text(json.dumps(out,indent=2)+'\n');(O/'native_dev_records.json').write_text(json.dumps(records,indent=2)+'\n');print(json.dumps(out,indent=2))

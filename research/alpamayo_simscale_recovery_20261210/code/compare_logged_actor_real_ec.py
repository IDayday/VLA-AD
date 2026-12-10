#!/usr/bin/env python3
"""Compare selected off-policy EC for the same recorded adjacent-state pairs."""
import json
from pathlib import Path
import numpy as np

R=Path(__file__).resolve().parent
D=R/'paired_recovery_20261208/auxiliary_label_audit/logged_actor_scorer_smoke/bounded_4gpu_pair_20261209/dev_evaluation'
data={}
for name in ('control','actor'):
    obj=json.loads((D/f'real_ec_{name}/predictions.json').read_text())
    if obj['state']!='passed' or obj['smoke'] or obj['states']!=206:raise ValueError('incomplete development predictions')
    data[name]={x['previous_token']:x for x in obj['records']}
if len(data['control'])!=206 or data['control'].keys()!=data['actor'].keys():raise ValueError('pair identity mismatch')
pairs=[(data['control'][t],data['actor'][t]) for t in sorted(data['control'])]
for a,b in pairs:
    for key in ('next_token','source_log','previous_index','previous_candidate_sha256','next_candidate_sha256','ec_oracle'):
        if a[key]!=b[key]:raise ValueError('mismatched '+key)
logs,ids=np.unique([a['source_log'] for a,b in pairs],return_inverse=True);cnt=np.bincount(ids)
draw=np.random.default_rng(42).integers(0,len(logs),(5000,len(logs)))
out={'state':'passed','states':len(pairs),'source_logs':len(logs),
     'changed_selection':sum(a['selected_index']!=b['selected_index'] for a,b in pairs),
     'scope':'recorded off-policy next state and fixed source-selected previous plan; EC only; no next-state safety or closed-loop claim','metrics':{}}
for key in ('selected_ec','ec_bce'):
    a=np.array([x[key] for x,_ in pairs]);b=np.array([x[key] for _,x in pairs]);delta=b-a
    sums=np.bincount(ids,weights=delta);boot=sums[draw].sum(1)/cnt[draw].sum(1)
    out['metrics'][key]={'control':float(a.mean()),'actor':float(b.mean()),'actor_minus_control':float(delta.mean()),'cluster_bootstrap95':np.quantile(boot,[.025,.975]).tolist()}
(D/'real_ec_summary.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))

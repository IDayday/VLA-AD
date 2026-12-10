#!/usr/bin/env python3
"""Separate selected-candidate failures from candidate coverage on held-out sets."""
import json
from collections import Counter
from pathlib import Path
import numpy as np

R=Path(__file__).resolve().parent
P=R/'paired_recovery_20261208'
D=P/'auxiliary_label_audit/logged_actor_scorer_smoke/bounded_4gpu_pair_20261209/dev_evaluation'
names=['collision','drivable_area','direction','traffic_light','progress','ttc','lane_keeping','history_comfort']
gates=[0,1,2,3,5]
out={'state':'passed','scope':'fixed candidates with native single-frame labels, per-state failures and overlapping components; not two-stage or closed-loop','datasets':{}}
for dataset in ('real','recovery'):
    file=D/f'{dataset}_control/predictions.json'; p=json.loads(file.read_text())
    expected=251 if dataset=='real' else 512
    if p['state']!='passed' or p['smoke'] or p['states']!=expected:raise ValueError('prediction coverage')
    label_root=P/('real_replay_safety/labels' if dataset=='real' else 'scorer_scale_4710/dev_diagnostics/labels')
    counts=Counter();sources={};records=[]
    for row in p['records']:
        t=row['token']; i=row['selected_index']
        with np.load(label_root/f'{t}.npz',allow_pickle=False) as z:
            if str(z['token'].item())!=t or str(z['candidate_sha256'].item())!=row['candidate_sha256'] or not z['v2_component_mask'].all():raise ValueError('label identity')
            c=z['v2_component_values'].copy();q=z['v2_single_frame_total'].copy()
        fail=[names[j] for j in gates if c[i,j]<.999]
        safe=(c[:,gates]>=.999).all(axis=1)
        counts['states']+=1;counts['selected_failed_any_gate']+=bool(fail)
        counts['selected_failed_and_safe_candidate_exists']+=bool(fail and safe.any())
        counts['selected_failed_and_safe_q_ge_08_exists']+=bool(fail and ((q>=.8)&safe).any())
        counts['all_candidates_fail_gate']+=bool(not safe.any())
        counts['selected_q_lt_08_but_q_ge_08_exists']+=bool(q[i]<.8 and (q>=.8).any())
        for f in fail:
            counts['selected_fail_'+f]+=1;sources.setdefault(f,set()).add(row['source_log'])
        records.append({'token':t,'source_log':row['source_log'],'selected':i,'failed_gates':fail,
                        'selected_q':float(q[i]),'best_q':float(q.max()),'safe_candidates':int(safe.sum())})
    out['datasets'][dataset]={'counts':dict(counts),'failed_gate_source_logs':{k:len(v) for k,v in sources.items()},
                              'selected_q_mean':float(np.mean([x['selected_q'] for x in records])),
                              'oracle_q_mean':float(np.mean([x['best_q'] for x in records])),'records':records}
summary={**out,'datasets':{k:{j:v for j,v in x.items() if j!='records'} for k,x in out['datasets'].items()}}
(D/'selected_failure_breakdown.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(summary,indent=2))

"""Join six repaired cases to prior 93 and report paired descriptive diagnostics."""
import collections
import json
from pathlib import Path

R=Path(__file__).resolve().parents[1]
old=R/'operations/g_first_round1_candidate_physics_20261125/results/summary.json'
new=R/'operations/g_first_round1_candidate_physics_retry_20261125/results/summary.json'
output=R/'operations/g_first_round1_candidate_physics_retry_20261125/PAIRED_DIAGNOSTICS.json'
a=json.loads(old.read_text());b=json.loads(new.read_text())
assert a['status']=='completed_with_failures' and b['status']=='passed'
assert len(a['records'])==99 and len(b['records'])==6
failed={(x['arm'],x['key']) for x in a['records'] if x['status']=='failed'}
repaired={(x['arm'],x['key']) for x in b['records']}
assert failed==repaired and len(failed)==6
rows=[x for x in a['records'] if x['status']=='completed_candidate_physics']+b['records']
assert len(rows)==99 and len({(x['arm'],x['key']) for x in rows})==99
arms=('real_only','random_synthesis','model_selected_synthesis')
group={}
for x in rows:
    assert x['status']=='completed_candidate_physics' and x['test_data_used'] is False
    key=(x['analysis_partition'],x['observation'])
    group.setdefault(key,{})[x['arm']]=x
assert len(group)==33 and all(set(x)==set(arms) for x in group.values())
out={'status':'passed','old_summary':str(old),'retry_summary':str(new),
     'repaired_cases':len(failed),'total_cases':len(rows),'test_data_used':False,
     'scope':'custom-world diagnostic; one seed and limited source sessions; not official EPDMS or a causal efficacy claim',
     'partitions':{}}
for part in ('optimization_holdout','TRAIN_diagnostic'):
    all_cases=[x for (p,_),x in group.items() if p==part]
    eligible=[x for x in all_cases if all(r['capability_evidence_applicable'] for r in x.values())]
    metrics={}
    for arm in arms:
        items=[x[arm] for x in eligible]
        categories=collections.Counter(x['raw_protocol_category'] for x in items)
        n=len(items)
        metrics[arm]={'eligible_cases':n,'category_counts':dict(categories),
          'mean_feasible_candidates':sum(x['feasible_candidate_count'] for x in items)/n if n else None,
          'mean_selected_raw_route_progress_m':sum(x['native_selected_metrics']['raw_route_progress_m'] for x in items)/n if n else None}
    out['partitions'][part]={'paired_scenes':len(all_cases),'jointly_applicable_scenes':len(eligible),
                             'unqualified_scenes':len(all_cases)-len(eligible),'arms':metrics}
assert out['partitions']['optimization_holdout']['paired_scenes']==15
assert out['partitions']['TRAIN_diagnostic']['paired_scenes']==18
with output.open('x') as f:json.dump(out,f,indent=2);f.write('\n')
print(json.dumps(out,indent=2))

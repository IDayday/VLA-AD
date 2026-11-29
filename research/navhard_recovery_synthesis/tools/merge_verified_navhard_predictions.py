"""Merge validated trajectory subsets without claiming full benchmark coverage."""
import argparse
import json
from pathlib import Path
import numpy as np

p=argparse.ArgumentParser()
p.add_argument('--source',type=Path,required=True)
p.add_argument('--summaries',type=Path,nargs='+',required=True)
p.add_argument('--output',type=Path,required=True)
a=p.parse_args()
source=json.loads(a.source.read_text());assert source['status']=='passed'
allowed={(r['stage'],r['token']) for r in source['records']};assert len(allowed)==len(source['records'])
merged={};duplicates=0
for path in a.summaries:
    report=json.loads(path.read_text())
    assert report['status']=='passed' and report['source']==str(a.source.resolve())
    assert report['optimizer_updates']==0 and report['uses_test_for_training'] is False
    assert report['model_variant']=='public ChainFlow with UNKNOWN navigation prompt compatibility fix'
    for row in report['records']:
        key=(row['stage'],row['token']);assert key in allowed
        with np.load(row['path']) as d:traj=d['trajectory'];assert traj.shape==(8,3) and np.isfinite(traj).all()
        if key in merged:
            with np.load(merged[key]['path']) as d:assert np.array_equal(d['trajectory'],traj),f'conflicting duplicate {key}'
            duplicates+=1
        else:merged[key]=row
out={'status':'passed','scope':'validated merged subset; not a complete benchmark result',
     'source':str(a.source.resolve()),'model_variant':'public ChainFlow with UNKNOWN navigation prompt compatibility fix',
     'uses_test_for_training':False,'uses_test_for_baseline_selection':True,'optimizer_updates':0,
     'covered_records':len(merged),'expected_full_records':len(allowed),'duplicates_verified':duplicates,
     'source_summaries':[str(p.resolve()) for p in a.summaries],
     'records':[merged[k] for k in sorted(merged)]}
assert merged and not a.output.exists()
a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps({k:out[k] for k in ['status','covered_records','expected_full_records','duplicates_verified']}))

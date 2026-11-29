"""Validate durable records from a terminal inference shard for later reuse."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

p=argparse.ArgumentParser()
p.add_argument('--partial',type=Path,required=True)
p.add_argument('--job-status',type=Path,required=True)
p.add_argument('--source-pins',type=Path,required=True)
p.add_argument('--output',type=Path,required=True)
a=p.parse_args()
job=json.loads(a.job_status.read_text())
assert job['state'] in ['done','failed'] and job.get('alive') is False, 'shard must be terminal'
assert job.get('returncode') is not None
pins=json.loads(a.source_pins.read_text())
for name,digest in pins.items():
    assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==digest, f'code pin changed: {name}'
partial=json.loads(a.partial.read_text());source=json.loads(Path(partial['source']).read_text())
assert partial['uses_test_for_training'] is False and partial['optimizer_updates']==0
assert partial['model_variant']=='public ChainFlow with UNKNOWN navigation prompt compatibility fix'
allowed={(x['stage'],x['token']) for x in source['records']}
seen=set()
for item in partial['records']:
    key=(item['stage'],item['token']);assert key in allowed and key not in seen;seen.add(key)
    with np.load(item['path']) as data:
        poses=data['trajectory'];assert poses.shape==(8,3) and np.isfinite(poses).all()
out=dict(partial)
out.update(status='passed',scope='validated durable subset of a terminal shard, not a passed full shard',
           recovered_from_partial=True,original_job_state=job['state'],original_returncode=job['returncode'],
           original_expected_records=partial['expected_records'],expected_records=len(seen),
           source_pins=str(a.source_pins.resolve()),partial_source=str(a.partial.resolve()),
           job_status=str(a.job_status.resolve()))
assert seen
a.output.parent.mkdir(parents=True,exist_ok=True)
assert not a.output.exists()
a.output.write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps({'status':'passed','recovered_count':len(seen),'original_expected':partial['expected_records']}))

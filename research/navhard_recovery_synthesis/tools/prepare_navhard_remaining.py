"""Build a missing-observation manifest from a verified trajectory subset."""
import argparse
import hashlib
import json
from pathlib import Path

p=argparse.ArgumentParser()
p.add_argument('--source',type=Path,required=True)
p.add_argument('--covered-summary',type=Path,required=True)
p.add_argument('--output',type=Path,required=True)
a=p.parse_args()
source=json.loads(a.source.read_text());covered=json.loads(a.covered_summary.read_text())
assert source['status']=='passed' and source['schema']=='navhard_observation_only_v1'
assert covered['status']=='passed' and covered['source']==str(a.source.resolve())
assert covered['uses_test_for_training'] is False and covered['optimizer_updates']==0
keys={(x['stage'],x['token']) for x in covered['records']}
assert len(keys)==len(covered['records'])
expected={(x['stage'],x['token']) for x in source['records']}
assert keys<=expected
rows=[x for x in source['records'] if (x['stage'],x['token']) not in keys]
assert rows and len(rows)+len(keys)==len(source['records'])
out=dict(source);out['records']=rows;out['scope']='remaining observations after independently validated prediction subset'
out['parent_source']=str(a.source.resolve());out['parent_source_sha256']=hashlib.sha256(a.source.read_bytes()).hexdigest()
out['excluded_verified_summary']=str(a.covered_summary.resolve());out['excluded_count']=len(keys)
assert not a.output.exists();a.output.parent.mkdir(parents=True,exist_ok=True)
a.output.write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps({'status':'passed','covered':len(keys),'remaining':len(rows),'total':len(expected)}))

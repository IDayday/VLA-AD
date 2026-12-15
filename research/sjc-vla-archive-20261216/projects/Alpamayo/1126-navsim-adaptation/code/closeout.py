"""Accept completed scientific outputs and verify user-facing policy entrypoints."""
import json
from pathlib import Path
from datetime import datetime,timezone
from hashlib import sha256
import numpy as np
from cohorts import TASK
w=TASK/'work'
read=lambda p:json.loads(p.read_text())
def digest(p):return sha256(p.read_bytes()).hexdigest()
pool=TASK.parents[1]/'compute-pool/pools/main/results'
receipts=list(w.glob('navadapt*-receipt.json'))+list((w/'full').glob('navadapt*.json'))
jobs={p.stem.removesuffix('-receipt') for p in receipts}
assert len(receipts)==len(jobs)
for tid in jobs:assert read(pool/(tid+'.json'))['status']=='COMPLETE'
base=read(w/'policy.json')
assert base=={'1.5':'baseline','edge-single':'wide'}
stats=read(w/'full/statistics.json'); test={}
for i in [1,2]:
    v=stats[str(i)]
    assert v['full']['scenes']==12146 and v['full']['logs']==136 and v['full']['sessions']==44
    assert v['pilot_error']<1e-10 and v['full']['ci'][0]>0 and v['other_logs']['ci'][0]>0
    test[i]=read(w/f'frequency/holdout/1.5/dense-v{i}.json')
    assert test[i]['endpoints']==96 and len(test[i]['seeds'])==3 and test[i]['ci'][0]>0
    assert read(w/f'frequency/confirm/1.5/dense-v{i}.json')['endpoints']==59
entry={}
for name,variant in base.items():
    c=read(w/'entry-smoke.json')[0];t=c['token']
    a=read(w/f'final-entry-{name}'/(t+'.json'));b=read(w/'smoke'/name/variant/(t+'.json'))
    assert (a['token'],a['seeds'],a['variant'])==(t,b['seeds'],variant)
    e=float(np.abs(np.subtract(a['plans'],b['plans'])).max())
    assert e<1e-6;entry[name]=e
assert read(w/'frequency/entry-parity.json')['max_error']==0
targets=[w/'full/statistics.json',w/'matched-reference.json',w/'pilot-sensitivity.json',w/'policy.json',
         w/'frequency/raw-test/coverage.json',w/'frequency/confirm/1.5/ACCEPTED.json',w/'frequency/holdout/1.5/ACCEPTED.json',
         TASK/'README.md',TASK.parent/'doc/work-output'/TASK.name/'report.html']
out=dict(status='accepted',time=datetime.now(timezone.utc).isoformat(),queue_jobs_completed=len(jobs),
         policy=base,production_entry_max_abs_error=entry,raw_entry_max_abs_error=0,
         full_test_scenarios=12146,seeds=[20261121,20261122,20261123],single_candidates_per_model_seed=1,
         external_10hz_test_endpoints=96,external_10hz_test_observations=188,
         outputs={str(p.relative_to(TASK.parent)):digest(p) for p in targets})
(TASK/'CLOSEOUT.json').write_text(json.dumps(out,indent=2))

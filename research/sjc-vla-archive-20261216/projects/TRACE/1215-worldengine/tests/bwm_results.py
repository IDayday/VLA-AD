from pathlib import Path
import json,hashlib,re,pickle,numpy as np
def record(tag):
    t=Path('logs/bwm-'+tag+'.log').read_text()
    events=re.findall(r'^(?:Processing (\S+)|Total successful scenarios generated: (\d+))$',t,re.M)
    data={}
    for name,count in events:
        if name:current=name
        else:data[current]=int(count)
    return data
old=record('unmodified');new=record('rotated')
assert list(old)==list(new) and len(old)==3
src=Path('work/bwm-rotated/published/variants/all_scenarios.pkl')
obj=pickle.loads(src.read_bytes())
assert len(obj)==sum(new.values())
differences={}
for base in new:
    keys=[key for key in obj if key.startswith(base+'-')]
    if len(keys)<2:continue
    a,b=[obj[k] for k in sorted(keys)[:2]]
    common=a['object_track'].keys() & b['object_track'].keys()
    norms={}
    for k in common-{'ego'}:
        x,y=a['object_track'][k]['state'],b['object_track'][k]['state']
        ok=(np.asarray(x['valid']).reshape(-1)>0)&(np.asarray(y['valid']).reshape(-1)>0)
        if ok.any():norms[k]=float(np.linalg.norm(x['position'][ok,:2]-y['position'][ok,:2],axis=1).max())
    differences[base]=dict(different_agents=sum(t>.01 for t in norms.values()),max_difference_m=max(norms.values(),default=0))
receipt=dict(prior=old,adapted=new,seed=20261122,attempt_limit_per_task=3,variant_count=len(obj),velocity_tests='velocity.json',
             sha256=hashlib.sha256(src.read_bytes()).hexdigest(),differences=differences,rendered=json.load(open('work/drive-generated/complete.json'))['scene'])
Path('receipts/bwm-smoke.json').write_text(json.dumps(receipt,indent=1))
print(sum(old.values()),sum(new.values()),differences)

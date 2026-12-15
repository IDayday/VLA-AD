"""Compare the real sixteen-device run to an independently executed DSW reference."""
import hashlib
import json
from pathlib import Path
import numpy as np


def load(path):return json.loads(Path(path).read_text())

def main():
    root=Path('runs/head-smoke-v1');run=load(root/'receipt.json');grid=load('config/train-smoke.json')
    expected={t['name'] for t in grid['trials']}
    if set(run['complete'])!=expected or run['failures'] or len(run['roster'])!=16:
        raise ValueError('Incomplete sixteen-device smoke')
    digests={}
    ref=load('runtime/direct-matched-ref16/TUNE-plans.json');tokens=sorted(ref)
    for trial in grid['trials']:
        p=root/trial['name'];r=load(p/'complete.json');pred=load(p/'TUNE-plans.json')
        arr=np.array([pred[t] for t in tokens]);
        if set(pred)!=set(tokens) or arr.shape!=(len(tokens),8,3) or not np.isfinite(arr).all():raise ValueError(f'Broken predictions: {p}')
        digests.setdefault(trial['seed'],set()).add(r['first_sample_sha256'])
    if any(len(items)!=1 for items in digests.values()):raise ValueError('Unequal first training exposures under one seed')
    proj=load(root/'matched-s1/TUNE-plans.json');dr=load('runtime/direct-matched-ref16/complete.json');rr=load(root/'matched-s1/complete.json')
    if dr['first_sample_sha256']!=rr['first_sample_sha256'] or dr['sources']!=rr['sources']:raise ValueError('DSW input or code differs from DLC reference')
    a,b=(np.array([o[t] for t in tokens]) for o in (ref,proj));dist=np.linalg.norm(a[...,:2]-b[...,:2],axis=-1);dy=np.abs(np.arctan2(np.sin(a[...,2]-b[...,2]),np.cos(a[...,2]-b[...,2])))
    record={'devices':16,'modes':len(expected),'scenes':len(tokens),'DSW_DLC_max_xy_m':float(dist.max()),'DSW_DLC_rms_xy_m':float(np.sqrt((dist**2).mean())),'DSW_DLC_max_yaw_rad':float(dy.max()),'same_first_exposures_by_seed':{k:list(v) for k,v in digests.items()}}
    record['pass']=record['DSW_DLC_rms_xy_m']<=.01 and record['DSW_DLC_max_xy_m']<=.05 and record['DSW_DLC_max_yaw_rad']<=.01
    Path('records/head-smoke-16.json').write_text(json.dumps(record,indent=2)+'\n');print(json.dumps(record),flush=True)
    if not record['pass']:raise SystemExit('Investigate platform differences before starting this recipe')

if __name__=='__main__':main()

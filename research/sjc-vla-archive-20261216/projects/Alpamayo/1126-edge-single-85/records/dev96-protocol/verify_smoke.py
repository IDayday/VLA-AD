"""Verify archived single-candidate output, including rollback identity."""
import argparse
from pathlib import Path
import numpy as np
from checkpoint import TASK,read,save,digest,checked,verify

p=argparse.ArgumentParser()
p.add_argument('id');p.add_argument('directory',type=Path);p.add_argument('--reference',type=Path);p.add_argument('--receipt',required=True,type=Path)
a=p.parse_args();verify(a.id)
folder=checked(a.id);manifest=folder/'manifests/smoke.json'
summary=[]
for row in read(manifest):
    token=row['token'];name=token+'.json';new=read(a.directory/name)
    arr=np.asarray(new['plans'])
    assert (new['version'],new['archive'],new['token'],new['candidate_count'],new['seeds'],new['manifest'])==(a.id,digest(folder/'CHECKPOINT.json'),token,1,[20261121],digest(manifest))
    assert arr.shape==(1,8,3) and np.isfinite(arr).all()
    error=None
    if a.reference:
        old=read(a.reference/name)
        assert old['token']==token and old['seeds']==new['seeds']
        error=float(np.max(np.abs(arr-np.asarray(old['plans']))))
        if error>1e-6:raise ValueError(f'Archive differs at {token}: {error}')
    summary.append(dict(token=token,max_abs_error=error))
a.receipt.parent.mkdir(parents=True,exist_ok=True)
save(a.receipt,dict(status='accepted',id=a.id,archive=digest(folder/'CHECKPOINT.json'),scenes=summary,reference=str(a.reference) if a.reference else None))

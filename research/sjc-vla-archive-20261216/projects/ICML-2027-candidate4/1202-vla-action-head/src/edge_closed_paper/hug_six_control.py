"""Audit each HUGSIM component on equal episodes for the six-head interpolation control."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import file_digest
import json
from pathlib import Path
import sys
import numpy as np

TASK=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(TASK/'src/edge_evening'))
from hug_pairs import episode

def main():
    authority=TASK/'runtime/edge-target-explore/six-hard-closure/first-full-paired.json'
    native=json.loads(authority.read_bytes())
    actors=('proposal-ensemble-se2-mean','six-hard-mean')
    paired=[]
    for arm in actors:
        identity=native['actual'][arm];complete=TASK/identity['path']
        with complete.open('rb') as stream:
            assert file_digest(stream,'sha256').hexdigest()==identity['sha256']
        directory=complete.parent/'episodes'/arm
        with ThreadPoolExecutor(max_workers=8) as pool:
            rows=dict(pool.map(episode,sorted(directory.rglob('accepted.json'))))
        assert len(rows)==436
        paired.append(rows)
    left,right=paired;ids=sorted(left)
    assert set(ids)==set(right)
    assert all(left[t][field]==right[t][field] for t in ids for field in ('first','seed','scenario','reconstruction','controller'))
    names,idx,n=np.unique([left[t]['reconstruction'] for t in ids],return_inverse=True,return_counts=True)
    assert len(names)==81
    draws=np.random.default_rng(271160).multinomial(81,np.full(81,1/81),size=10000)
    def values(d,k):
        return np.array([d[t]['metrics'][k] for t in ids])
    def summary(x):
        boot=(draws@np.bincount(idx,weights=x))/(draws@n)
        return {'delta':float(x.mean()),'ci95':np.quantile(boot,[.025,.975]).tolist()}
    result={}
    for key in ('hdscore','rc','pdms','nc','dac','ttc','c'):
        l=values(left,key);r=values(right,key)
        result[key]={'one_third':float(l.mean()),'zero':float(r.mean()),**summary(l-r)}
    r1,r0=values(left,'rc'),values(right,'rc')
    q1,q0=values(left,'pdms'),values(right,'pdms')
    route=(r1-r0)*(q1+q0)/2;quality=(q1-q0)*(r1+r0)/2
    residual=np.abs(route+quality-(values(left,'hdscore')-values(right,'hdscore'))).max()
    assert residual<1e-12
    known=native['matched']['full']['B_minus_hard']
    assert np.allclose(result['hdscore']['ci95'],known['ci95'],rtol=0,atol=1e-12)
    out={'contrast':'first complete matched six-head runs, one-third minus zero, different physical nodes',
         'scenarios':436,'reconstructions':81,'draws':10000,'seed':271160,'native':native['actual'],
         'metrics':result,'symmetric_product':{'route':summary(route),'quality':summary(quality),'max_reconstruction_error':float(residual)}}
    p=TASK/'results/evening-scorecard/closed-deployment/six-hard-hug-components.json'
    p.write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps({'metrics':result,'decomposition':out['symmetric_product']},indent=1))
if __name__=='__main__':main()


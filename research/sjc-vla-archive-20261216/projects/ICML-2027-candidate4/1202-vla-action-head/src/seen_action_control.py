"""Repeat the disclosed-action oracle at the same 32-site exposure and decision budgets as cross-fitting."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

from heldout_action import CELLS, TIE, sha
from heldout_action_math import METHODS, predict
from paired_scores import clustered


def run_cell(job):
    root, heldout, name = job
    src = root/name/'evidence/evidence.npz'
    proof = json.loads(src.with_name('complete.json').read_text())
    if sha(src)!=proof['evidence_sha256']:
        raise ValueError('Changed E-only menu')
    with np.load(src,allow_pickle=False) as f:
        ids, poses, utility, rows = (f[k] for k in ('eid','ep','eq','rows'))
    with np.load(heldout/(name+'.npz'),allow_pickle=False) as f:
        if not np.array_equal(ids,f['eid']) or not np.array_equal(rows,f['rows']) or not np.array_equal(utility,f['q_E']):
            raise ValueError('Disjoint-action results used different E sites')
        sessions=f['sessions']; blind_regret=f['regret_primary']
    seen=np.empty((len(rows),len(METHODS)))
    rng=np.random.default_rng(270899)
    for i,(e,q) in enumerate(zip(poses,utility,strict=True)):
        loss,*_ = predict(e,e,q,rng)
        selected=(loss<=loss.min(1,keepdims=True)+TIE).argmax(1)
        seen[i]=q.max()-q[selected]
        seen[i,-1]=q.max()-q.mean()
    return name, rows, sessions, seen, blind_regret


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--blind',type=Path,required=True)
    p.add_argument('--heldout',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--workers',type=int,required=True)
    a=p.parse_args()
    registry=json.loads((a.heldout/'complete.json').read_text())
    if sha(a.blind/'complete.json')!=registry['blind_sha256']:
        raise ValueError('Need an accepted disjoint-action registry')
    for name in CELLS:
        if sha(a.heldout/(name+'.npz'))!=registry['files_sha256'][name+'.npz']:
            raise ValueError('A revealed file differs from its receipt')
    with ProcessPoolExecutor(a.workers) as pool:
        output={cell:(rows,sessions,seen,disjoint) for cell,rows,sessions,seen,disjoint in
                pool.map(run_cell,[(a.blind,a.heldout,cell) for cell in CELLS])}
    records={}
    for cond in ('random_id','geometry_block'):
        for v in ('v1','v2'):
            x,y=(output[f'{cond}-fold{fold}-{v}'] for fold in (0,1))
            if not np.array_equal(x[0],y[0]) or not np.array_equal(x[1],y[1]):
                raise ValueError('Fold identity changed')
            seen=(x[2]+y[2])/2; unseen=(x[3]+y[3])/2
            if not np.allclose(seen[:,-1],unseen[:,-1],atol=1.e-12,rtol=0):
                raise ValueError('Equal-size crossed halves must have identical uniform baselines after averaging')
            modes={}
            for j,method in enumerate(METHODS):
                modes[str(method)]={'seen_points':float(100*seen[:,j].mean()),'unseen_points':float(100*unseen[:,j].mean()),
                    'unseen_minus_seen':clustered(100*(unseen[:,j]-seen[:,j]),x[1])}
            records[f'{cond}-{v}']=modes
    payload={'status':'verified_equal_32_decisions_and_32_supervision_sites','origin':'follow-up size control after cross-fit reveal',
             'scenes':len(x[0]),'sessions':len(set(x[1])), 'revealed_registry_sha256':sha(a.heldout/'complete.json'),
             'code_sha256':sha(Path(__file__)),'methods':records}
    with a.out.open('x') as f:json.dump(payload,f,indent=2,allow_nan=False)
    print(payload['status'],payload['scenes'],flush=True)


if __name__=='__main__':main()

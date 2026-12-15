"""Generate a reproducible epoch of sampler indices, leaving the canonical nCoC index unique."""
from common import *
import numpy as np

def epoch(rows,seed,epoch_idx):
    rng=np.random.default_rng([seed,epoch_idx])
    n=len(rows)
    permutation=sorted(rng.permutation(n),key=lambda i:(rows[i]['tier'],rows[i]['category'],rows[i]['world_model'],rows[i]['behaviour']))
    weights=np.array([rows[i]['mass'] for i in permutation])
    if np.any(weights<=0) or abs(weights.sum()-1)>1e-8:raise ValueError('Invalid sample masses')
    edges=np.cumsum(weights)/weights.sum()*n
    edges[-1]=float(n)
    indices=np.asarray(permutation)[np.searchsorted(edges,np.arange(n)+rng.random(),side='right')]
    rng.shuffle(indices)
    counts=np.bincount(indices,minlength=n)
    err=np.max(abs(counts-n*np.array([r['mass'] for r in rows])))
    if counts.max()>3 or err>1.000001:raise ValueError('Oversampling limit')
    return indices.tolist()

def preview(folder,real_index=None):
    profiles=list(lines(folder/'sampling-pool.jsonl'))
    if real_index and [r['sample_id'] for r in read(real_index/'manifest.json')]!=[r['sample_id'] for r in profiles]:
        raise ValueError('Sampler keys differ from the approved index')
    n=len(profiles);trials=[];seen=set()
    for e in range(3):
        order=epoch(profiles,20261121,e)
        chosen=[profiles[i] for i in order]
        count=Counter(r['tier'] for r in chosen);wm=sum(r['world_model'] for r in chosen)
        if any(abs(count[k]-q*n)>1.00001 for k,q in enumerate([.4,.4,.2],1)) or not .35<=wm/n<=.45:
            raise ValueError('Unbalanced simulated draws')
        seen.update(order)
        trials.append(dict(epoch=e,draw_count=n,unique=len(set(order)),maximum_repeats=max(Counter(order).values()),
            wm=wm,tiers=count,cumulative_unique=len(seen),counts=Counter(r['category'] for r in chosen)))
        save_json(folder/f'sampler-{e}.json',dict(index_type='approved' if real_index else 'preview_only',indices=order,
            source_sha256=digest(folder/'sampling-pool.jsonl'),train_sha256=digest(real_index/'TRAIN.json') if real_index else None))
    summary=dict(status='PREVIEW_ONLY' if not real_index else 'SAMPLER_READY',trained=False,seed=20261121,
        independent_draws_unique=read(folder/'sampling.json')['preview_unique'],epochs=trials)
    save_json(folder/'draw-coverage.json',summary)
    print('COVERAGE',summary['independent_draws_unique'],[(r['unique'],r['maximum_repeats'],r['wm']) for r in trials])
if __name__=='__main__':preview(ROOT/'release')

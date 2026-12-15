"""Export the fitted readouts through the same CPU actor used for native driving."""

import os

import numpy as np
import torch

from bc_g2_teacher_evaluate import Actor, BASE, FROZEN, MODES, NAV, OUT, PREVIOUS, TASK, bridge, digest, freeze, raw, read, verify, write
from bc_expand import mapper


@torch.inference_mode()
def main():
    torch.set_num_threads(int(os.environ.get('BC_EXACT_ACTOR_THREADS','10')))
    freeze()
    locked=read(FROZEN)['identities']
    original=PREVIOUS/'NAVTEST/bc-mean-joint-a33.json'
    verify(original,read(original.with_name('exports.json'))['outputs']['bc-mean-joint-a33'])
    tokens=raw('TEST','token').astype(str)
    aux=raw('TEST','aux')
    features=mapper('TEST')
    online={name:Actor(TASK/locked[name]['path']) for name in MODES.values()}
    plans={name:np.empty((len(tokens),8,3),np.float32) for name in online}
    done=np.full(len(tokens),False)
    for block in np.unique(features.coordinates[:,0]):
        rows=np.flatnonzero(features.coordinates[:,0]==block)
        for i in range(0,len(rows),32):
            ids=rows[i:i+32]
            obs=features.gather(ids)
            state=torch.from_numpy(aux[ids])
            for name,model in online.items():
                plans[name][ids]=model(obs['z'],obs['query'],state).numpy()
            done[ids]=True
    if len(tokens)!=12146 or not done.all() or any(not np.isfinite(p).all() for p in plans.values()):
        raise ValueError('Incomplete full official NAVTEST production actor predictions')
    previous=read(original)
    plans[BASE]=np.asarray([previous[token] for token in tokens])
    hashes={}
    for name,array in plans.items():
        path=NAV/f'{name}.json'
        write(path,dict(zip(tokens.tolist(),array.tolist(),strict=True)))
        hashes[name]=digest(path)
    write(NAV/'exports.json',{'rows':len(tokens),'bound':digest(FROZEN),'files':hashes,'aliases':{k:k for k in hashes},
          'actor_input':features.plan_sha,'executable_actor_device':'CPU, exact deployed backend for HUGSIM and WOD'})
    bridge()
    print(hashes,flush=True)


if __name__=='__main__':
    main()

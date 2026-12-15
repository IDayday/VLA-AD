"""Score complete local driving commands under both official single-submission evaluators."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
from pathlib import Path

import numpy as np

import clean_bank_score as native
from clean_bank import score
from residual_motion import controls, deform
from residual_panel import BASE, PANEL, ROOT, read, sha
from tracking_geometry import load_vocabulary


def initialize(version):
    global V, WORDS, U
    V = version
    score.initialize(version, 'TRAIN', .1, ROOT/'cache/local-motion-v1'/('runtime-'+version))
    WORDS = load_vocabulary()
    U = controls()


def measure(block):
    collected=[]
    max_error=0.
    for index, token, action_id in block:
        log,path=CASES[token]
        cache=score.load_cache(path)
        score.verify_cache_identity(cache,V,log,token)
        native.poses=deform(WORDS[action_id],U)
        zero=len(U)//2
        if not np.array_equal(native.poses[zero],WORDS[action_id]):
            raise ValueError('The zero correction changed the actual deployment command')
        ids=np.arange(len(U))
        labels=native.vectorized_labels(cache,ids,V)
        probes=[zero, (index*73+11)%len(U)] if len(block)<=2 else [(index*73+11)%len(U)]
        for j in probes:
            independent=native.native_labels(cache,j,V,'TRAIN',log,token)
            error=float(np.abs(independent-labels[j]).max())
            max_error=max(max_error,error)
            if error>1e-8:raise ValueError(f'Official singleton mismatch of {error} for {token}')
        if not np.isfinite(labels).all() or (labels< -1e-8).any() or (labels>1+1e-8).any():
            raise ValueError('Invalid expected native metric')
        collected.append(labels.astype(np.float32))
    return np.array(collected), max_error


def main(a):
    global CASES
    base=BASE/('fixture' if a.fixture else 'base')
    frozen=read(base/'PASS.json')
    if (frozen['status']!='PASS' or frozen['panel']!=sha(PANEL) or frozen['sha256']!=sha(base/'chosen.npz')):
        raise ValueError('Base decisions or roster changed')
    roster=read(PANEL)['rows']
    with np.load(base/'chosen.npz') as z:
        ix=z['indices'];tokens=z['token'];actions=z['action']
    if list(tokens)!=[roster[i]['token'] for i in ix]:raise ValueError('Base decision binding mismatch')
    catalog,_,_=score.population('TRAIN',a.version)
    CASES={str(t):catalog[str(t)] for t in tokens}
    folder=BASE/('native-fixture' if a.fixture else 'native')/a.version
    folder.mkdir(parents=True,exist_ok=True)
    seal={'base':frozen['sha256'],'panel':sha(PANEL),'code':sha(Path(__file__)),
          'motion':sha(ROOT/'src/residual_motion.py'),'native':sha(Path(native.__file__)),
          'grid':controls().tolist(),'version':a.version,'block':a.block}
    ident=folder/'seal.json'
    if ident.exists() and read(ident)!=seal:raise ValueError('Changed local factorial identity')
    if not ident.exists():score.dump(ident,seal)
    rows=list(zip(ix.tolist(),tokens.tolist(),actions.tolist(),strict=True))
    blocks=[rows[i:i+a.block] for i in range(0,len(rows),a.block)]
    pending=[];errors=[]
    for j,b in enumerate(blocks):
        path=folder/f'block-{j:04d}.npz'
        if path.with_suffix('.json').exists():
            record=read(path.with_suffix('.json'))
            if record['sha256']!=sha(path) or record['tokens']!=[r[1] for r in b]:
                raise ValueError(f'Invalid prior block {j}')
        else:pending.append((j,b))
    if pending:
        with ProcessPoolExecutor(max_workers=min(a.workers,len(pending)),mp_context=mp.get_context('fork'),
                                 initializer=initialize,initargs=(a.version,)) as executor:
            for (j,b),(arr,err) in zip(pending,executor.map(measure,(b for _,b in pending)),strict=True):
                path=folder/f'block-{j:04d}.npz'
                tmp=path.with_suffix('.pending.npz')
                np.savez_compressed(tmp,metrics=arr);tmp.replace(path)
                score.dump(path.with_suffix('.json'),{'sha256':sha(path),'tokens':[r[1] for r in b],'max_error':err})
    parts=[]
    for j in range(len(blocks)):
        path=folder/f'block-{j:04d}.npz'
        with np.load(path) as z:parts.append(z['metrics'])
        errors.append(read(path.with_suffix('.json'))['max_error'])
    labels=np.concatenate(parts)
    names=score.V1_FIELDS if a.version=='v1.1' else native.V2_FIELDS
    if labels.shape!=(len(tokens),len(controls()),len(names)):raise ValueError('Incomplete local action lattice')
    target=folder/'labels.npz';tmp=target.with_suffix('.pending.npz')
    np.savez_compressed(tmp,token=tokens,action=actions,controls=controls(),metrics=labels,fields=np.array(names))
    tmp.replace(target)
    score.dump(folder/'PASS.json',{'status':'PASS','version':a.version,'rows':len(tokens),'candidates':len(controls()),
                   'maximum_singleton_error':max(errors),'singleton_checks':sum(len(b)*(2 if len(b)<=2 else 1) for b in blocks),
                   'sha256':sha(target),'seal':sha(ident)})
    print('complete',a.version,len(tokens),max(errors),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--version',choices=['v1.1','v2.2'],required=True);p.add_argument('--workers',type=int,default=48)
    p.add_argument('--block',type=int,default=16);p.add_argument('--fixture',action='store_true')
    main(p.parse_args())

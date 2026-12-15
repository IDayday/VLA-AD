"""Frozen geometry and E-only inputs for the cross-menu study."""
from itertools import product
import json
from pathlib import Path

import numpy as np

from adaptive_metric_data import MENU, box
from continuous_ranking_cell_data import LSCALE, dot_sign_exact
from features_data import TASK
from features_pack import sha
from heldout_action import CELLS, PAIR_SEED, fold_identity, stable_hash, geometry, slot_arrays
from heldout_action_eval import verify_seal, load_npz

CONFIG=TASK/'config/cross-menu-v1.json'
CONTRACT=TASK/'research/cross-menu-contract.md'
LOCK=TASK/'records/cross-menu-contract-lock.json'
GEOM=TASK/'runtime/heldout_action_full_geometry'
BLIND=TASK/'runtime/heldout_action_full_blind'
EPS=1e-5
HIGH=.05
SPLIT=270942
MODES=('merged','two_groups')


def read(p):
    return json.loads(Path(p).read_bytes())


def save(p,data):
    with Path(p).open('x') as f:
        json.dump(data,f,ensure_ascii=False,indent=2,allow_nan=False)
        f.write('\n')


def lock():
    ref=read(LOCK)
    for file in (CONFIG,CONTRACT):
        if ref['sha256'][str(file.relative_to(TASK))]!=sha(file):
            raise ValueError('Cross-menu contract or implementation constants changed')
    if ref['status']!='FROZEN_BEFORE_CROSS_MENU_COMPUTE':
        raise ValueError('Expected original registered experiment')
    return sha(LOCK)


def own(path):
    out=Path(path).resolve()
    for root in (TASK/'runtime',TASK/'records',TASK/'results'):
        if out.is_relative_to(root) and out!=root and out.relative_to(root).parts[0].startswith('cross-menu-'):
            return out
    raise ValueError('Choose a new project-local cross-menu-* output')


def layout(shard,shards,smoke,finite):
    lock()
    stem,rec,g=geometry(GEOM)
    registry,paths=verify_seal(stem,rec,BLIND)
    with np.load(MENU/'TRAIN.npz',allow_pickle=False) as data:
        population=np.unique(data['pair_id'])
    order=np.random.default_rng(PAIR_SEED).choice(population,1024,replace=False)
    if len(g['rows'])!=2048 or len(set(g['sessions']))!=130 or set(order)!=set(g['pair_id']):
        raise ValueError('Frozen held-out parent does not have the original 2,048 scene pairs')
    ordered=order if finite else order[:128]
    if smoke:
        ordered=ordered[:smoke]
    part=np.array_split(ordered,shards)[shard]
    selected=np.flatnonzero(np.isin(g['pair_id'],part))
    if len(selected)!=2*len(part) or not len(part):
        raise ValueError('The layout must contain intact, nonempty pairs')
    return g,rec,paths,part,selected


def e_input(path,cell,picks,g):
    # Accept only a single earlier E-only deck in this worker.
    deck=load_npz(path)
    if set(deck)!={'rows','eid','did','ep','dp','eq','pair_id'}:
        raise ValueError('Unexpected score or auxiliary field in E-only input')
    e,d=slot_arrays(g,cell)
    a=np.arange(len(e))[:,None]
    eids,dids=g['ids'][a,e],g['ids'][a,d]
    if (not np.array_equal(deck['rows'],g['rows']) or not np.array_equal(deck['pair_id'],g['pair_id'])
            or not np.array_equal(deck['eid'],eids) or not np.array_equal(deck['did'],dids)
            or not np.array_equal(deck['ep'],g['phi'][a,e]) or not np.array_equal(deck['dp'],g['phi'][a,d])
            or not np.isfinite(deck['eq']).all()
            or np.any(np.sort(np.concatenate((e,d),axis=1),axis=1)!=np.arange(64))):
        raise ValueError('E-only or query geometry differs from the frozen two-deck partition')
    return {k:v[picks] for k,v in deck.items()}


def prepare_one(row,cell):
    kind,fold,_=fold_identity(cell)
    xyz=np.concatenate((row['ep'],row['dp']))
    if xyz.shape!=(64,32) or row['eq'].shape!=(32,) or set(row['eid'])&set(row['did']):
        raise ValueError('Expect project 64 with unique disjoint 32+32 IDs')
    salt=lambda i: stable_hash(int(row['pair_id']),('random_id','geometry_block')[kind],fold,SPLIT,int(row['eid'][i]))
    order=np.asarray(sorted(range(32),key=lambda i:(salt(i),row['eid'][i])))
    idx=np.arange(32,dtype=int)
    groups={}
    for mode,parts in (('merged',[idx]),('two_groups',[np.sort(order[::2]),np.sort(order[1::2])])):
        groups[mode]=[]
        for group in parts:
            scores=row['eq'][group]
            high=scores>=max(scores)-HIGH
            groups[mode].append((group[high],group[~high]))
    return xyz,groups


def combos(groups):
    return list(product(*(hi.tolist() for hi,_ in groups)))


def constraints(xyz,groups,combo,decision):
    out=[]
    for (_,bad),a in zip(groups,combo,strict=True):
        out.extend((a,int(b)) for b in bad if np.any(xyz[a]!=xyz[b]))
    close=32+decision
    out.extend((close,b) for b in range(32,64) if np.any(xyz[close]!=xyz[b]))
    return np.asarray(out,dtype=int).reshape(-1,2)


def bits(a,b):
    return [[int(x),int(y)] for x,y in zip(a,b,strict=True)]


def compare(xyz,p,a,other):
    if not len(other):
        return True
    am=xyz[a]
    bm=xyz[other]
    m=(bm-am)*(2*p-bm-am)
    terms=np.sum(m,axis=1)
    envelope=np.sum((abs(am)+abs(bm))*(2*abs(p)+abs(am)+abs(bm)),axis=1)*2**-43
    if np.any(terms>envelope):
        return False
    w=np.ones(32,dtype=int)
    return all(dot_sign_exact(p,am,xyz[j],w)<=0 for j in np.asarray(other)[np.abs(terms)<=envelope])


def legal(xyz,p,groups,combo,decision):
    p=np.asarray(p)
    lo,hi=box()
    return bool(p.shape==(32,) and np.isfinite(p).all() and np.all(p>=lo) and np.all(p<=hi)
                and all(a in h and compare(xyz,p,a,b) for (h,b),a in zip(groups,combo,strict=True))
                and (decision is None or compare(xyz,p,32+decision,np.arange(32,64))))


def witness_at(xyz,z,groups):
    lo,hi=box()
    if np.any(z<lo) or np.any(z>hi):
        return None
    distance=np.square(xyz-z).sum(1)
    chosen=[]
    for high,bad in groups:
        order=high[np.argsort(distance[high],kind='stable')]
        found=next((int(j) for j in order if compare(xyz,z,j,bad)),None)
        if found is None:
            return None
        chosen.append(found)
    v=distance[32:]
    options=np.flatnonzero(v<=v.min()+2**-37*(1+v.max()))
    near=[int(j) for j in options if compare(xyz,z,32+j,np.arange(32,64))]
    if not near:
        raise ArithmeticError('Exact closed Voronoi cells must cover the box')
    return chosen,near


def finite_sites(xyz,groups):
    hits={}
    for i,z in enumerate(xyz):
        result=witness_at(xyz,z,groups)
        if result:
            e,possible=result
            for j in possible:
                hits.setdefault(j,{'choice':e,'z':z.tolist(),'center_slot':i,'kind':'finite'})
    return hits


def plane(xyz,rows):
    left,right=rows.T
    u=xyz[left]-xyz[right]
    denom=np.sqrt(np.sum(u*u,axis=1))
    if np.any(denom<=0):
        raise ValueError('Omit only exact duplicate constraints')
    h=u/denom[:,None]
    m=(h*(xyz[left]+xyz[right])*.5).sum(1)
    return h,m


def guard(xyz,pop=1):
    lo,hi=box()
    mag=max(np.max(abs(xyz)),np.max(abs(lo)),np.max(abs(hi)))
    return max(3e-8,2**-39*(1+pop)*(1+mag))


def solver_bound(xyz,rows,active,units):
    if not len(active):
        return 0.
    h,m=plane(xyz.astype(np.longdouble),rows[np.asarray(active)])
    lam=np.asarray(units,dtype=np.longdouble)/LSCALE
    lo,hi=box()
    moment=lam@h
    value=lam@m-np.maximum(lo*moment,hi*moment).sum()
    return float(max(0.,value-guard(xyz,len(active))))

"""Bind true singleton and two-frame supervision and a geometry-only one-to-one proposal correspondence."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from pack_labels import atomic_json
from policy_credit_panel import BASE,PANEL
from residual_panel import read,sha
from tracking_geometry import load_vocabulary


def motion_traces():
    p=load_vocabulary().astype(np.float64)
    full=np.pad(p,((0,0),(1,0),(0,0)))
    vel=np.diff(full[...,:2],axis=1)/.1
    dh=np.diff(np.unwrap(full[...,2],axis=1),axis=1)/.1
    angles=.5*(full[:,:-1,2]+full[:,1:,2])
    c,s=np.cos(angles),np.sin(angles)
    forward=vel[...,0]*c+vel[...,1]*s
    side=-vel[...,0]*s+vel[...,1]*c
    return np.stack((forward/6.,side/2.,dh/.4),axis=-1)


def match_chunk(part):
    result=[]
    for u,v in EDGES[part]:
        gap=round((CLOCK[v]-CLOCK[u])*1e-5)
        if not 1<=gap<=5:raise ValueError('Invalid physical-time matching')
        left=TRACES[IDS[u],gap:,:].reshape(64,-1);right=TRACES[IDS[v],:-gap,:].reshape(64,-1)
        cost=cdist(left,right,'sqeuclidean')
        i,j=linear_sum_assignment(cost);shift=np.empty(64,dtype=np.uint8);shift[j]=i
        result.append(shift)
    return np.stack(result)


def main(a):
    global IDS,CLOCK,TRACES,EDGES
    native=BASE/('native-fixture' if a.fixture else 'native');obs=BASE/('fixture' if a.fixture else 'TRAIN')
    bindings={}
    values=[]
    for v in ('v1.1','v2.2'):
        d=native/v;receipt=read(d/'PASS.json')
        if receipt['max_error']>1e-8 or sha(d/'feedback.npz')!=receipt['sha256']:raise ValueError('Invalid normalized native labels')
        bindings[v]=receipt['sha256']
        with np.load(d/'feedback.npz') as z:
            values.append(z['metrics']);names=z['fields'].tolist()
            if v=='v1.1':TOK=z['token'];IDS=z['ids'];v1names=names
            else:
                if not np.array_equal(TOK,z['token']) or not np.array_equal(IDS,z['ids']):raise ValueError('Inconsistent action identities')
                EDGES=z['edges'];bits=z['bits'];CLOCK=z['clock'];v2names=names
    with np.load(obs/'menu.npz') as z:
        if not np.array_equal(z['ids'],IDS) or not np.array_equal(z['token'],TOK):raise ValueError('Different causal menu and native supervision')
    sources=read(PANEL)['rows'][:len(TOK)]
    if list(TOK)!=[r['token'] for r in sources]:raise ValueError('Input order mismatch')
    a1,a2=values
    primary=np.stack([a1[:,:,v1names.index('score')],a2[:,:,v2names.index('score_no_ec')]],axis=-1)
    g=a2[:,:,[v2names.index(k) for k in ('no_at_fault_collisions','drivable_area_compliance','driving_direction_compliance','traffic_light_compliance')]].prod(-1)
    pdeg=np.zeros(len(TOK),dtype=np.int8);pdeg[EDGES[:,1]]=1
    if len(set(EDGES[:,1]))!=len(EDGES) or len(set(EDGES[:,0]))!=len(EDGES):raise ValueError('Adjacency is not a collection of paths')
    saved_part=np.array([r['part'] for r in sources])
    if not np.all(saved_part[EDGES[:,0]]==saved_part[EDGES[:,1]]):raise ValueError('Split crossed an edge')
    TRACES=motion_traces()
    chunks=np.array_split(np.arange(len(EDGES)),min(len(EDGES),max(1,a.workers*3)))
    if a.workers>1:
        with ProcessPoolExecutor(max_workers=min(len(chunks),a.workers),mp_context=mp.get_context('fork')) as pool:
            align=np.concatenate(list(pool.map(match_chunk,chunks)))
    else:align=np.concatenate([match_chunk(k) for k in chunks])
    if not np.all(np.sort(align,axis=1)==np.arange(64)):raise ValueError('Physical alignment not one to one')
    dest=BASE/('learning-fixture' if a.fixture else 'learning');dest.mkdir(parents=True,exist_ok=True)
    p=dest/'feedback.npz';tmp=p.with_suffix('.pending.npz')
    np.savez_compressed(tmp,token=TOK,ids=IDS,role=saved_part,session=[r['session'] for r in sources],
             unary=primary,gate=g,fields=a2[:,:,:8],edges=EDGES,bits=bits,matched_previous=align,incoming=pdeg,
             fields_order=np.array(v2names[:8]),clock=CLOCK)
    tmp.replace(p)
    atomic_json(dest/'PASS.json',{'status':'PASS','sha256':sha(p),'sources':bindings,'observations':len(TOK),
                     'edges':len(EDGES),'pair_entries':len(EDGES)*4096,'alignment':'Hungarian body-frame forward, lateral speed and yaw-rate RMS on physical commands'})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--fixture',action='store_true');p.add_argument('--workers',type=int,default=10);main(p.parse_args())

"""Registered data and certificate arithmetic for continuous ranking cells."""
from collections import defaultdict
from fractions import Fraction
import gzip
import json
import math
from pathlib import Path

import numpy as np

from adaptive_metric_data import PROTOCOLS, box, edges, load_design, MENU
from features_data import TASK
from features_pack import sha

CONTRACT = TASK/'research/continuous-ranking-cell-contract.md'
LOCK = TASK/'records/continuous-ranking-cell-contract-lock.json'
DISCRETE = TASK/'runtime/ranking_decision_full'
MODES = ('fixed','group3','diag32')
TOL = 1e-5
OPT_TOL = 2e-6
HIGH = .05
WSCALE = 1 << 37
LSCALE = 1 << 46


def load_json(path):
    return json.loads(Path(path).read_bytes())


def locked():
    ref=load_json(LOCK)
    if ref['status']!='frozen_before_new_solve_or_statistics' or ref['sha256']!=sha(CONTRACT):
        raise ValueError('Continuous decision contract changed')
    return ref['sha256']


def mode_arrays(mode):
    group={'fixed':np.zeros(32,dtype=int),'group3':np.tile((0,1,2,2),8),'diag32':np.arange(32)}[mode]
    counts=np.bincount(group)
    bounds=(1.,1.) if mode=='fixed' else (.25,4.)
    return group,counts,bounds


def quantize_weights(w,counts,bounds):
    lower,upper=(int(x*WSCALE) for x in bounds)
    x=np.clip(np.rint(np.asarray(w)*WSCALE).astype(np.int64),lower,upper)
    expected=32*WSCALE
    remainder=expected-int(counts@x)
    for j,c in sorted(enumerate(counts),key=lambda pair: -pair[1]):
        step=(1 if remainder>=0 else -1)*(abs(remainder)//c)
        use=int(np.clip(step,lower-x[j],upper-x[j]))
        x[j]+=use
        remainder-=use*c
    # All mode count vectors have weights 1, or the normalized pattern [1,1,2].
    # If both least-mass groups were at one boundary, move one larger group a quantum.
    if remainder:
        found=False
        for j in range(len(x)):
            for move in (-1,1):
                if not lower<=x[j]+move<=upper:
                    continue
                needed=remainder-move*counts[j]
                for g,c in enumerate(counts):
                    if g!=j and needed%c==0 and lower<=x[g]+needed//c<=upper:
                        x[j]+=move
                        x[g]+=needed//c
                        found=True
                        break
                if found:
                    break
            if found:
                break
    if int(counts@x)!=expected:
        raise ValueError('Unable to quantize weights with their exact binarity and budget')
    return x


def unpack_weights(encoded,counts,bounds):
    if len(encoded)!=len(counts) or any(type(z) not in (int,np.int64) for z in encoded):
        raise ValueError('Weights must use integral dyadic encoding')
    a=np.asarray(encoded,dtype=np.int64)
    lo,hi=(int(x*WSCALE) for x in bounds)
    if (a<lo).any() or (a>hi).any() or int(counts@a)!=32*WSCALE:
        raise ValueError('Primal weight budget or bounds violated')
    return a.astype(float)/WSCALE


def pair_coeff(p,a,b):
    diff=p[a]-p[b]
    span=np.sqrt(np.sum(diff*diff,axis=-1))
    if np.any(span<=0):
        raise ValueError('Nonzero rows required before normalizing geometry')
    h=diff/span[:,None]
    m=h*((p[a]+p[b])*.5)
    return h,m


def competitors(points,index):
    return np.flatnonzero(np.any(points!=points[index],axis=1))


def primal_plan(points, q, mode):
    group, counts, bounds=mode_arrays(mode)
    left,right,deleted=edges(points,q)
    low,high=box()
    return {'points':points,'q':q,'e':(left,right),'removed':deleted,'mode':mode,
            'group':group,'counts':counts,'w_bounds':bounds,'box':(low,high)}


def dot_sign_exact(point,a,b,weights_int):
    # Inputs are serialized binary floating values. Exact rational fallback decides closed ties.
    result=Fraction(0)
    for x,y,z,w in zip(point,a,b,weights_int,strict=True):
        if y==z:
            continue
        X,A,B=map(lambda v:Fraction.from_float(float(v)),(x,y,z))
        result+=int(w)*(B-A)*(2*X-A-B)
    return (result>0)-(result<0)


def exact_cell(points,j,p,wu,group):
    other=competitors(points,j)
    w=np.asarray(wu)[group]
    # Use the product of differences to avoid subtracting nearly equal squared distances.
    diff=(points[other]-points[j])*(2*p-points[other]-points[j])
    vec=(diff*w).sum(1)
    # A deliberately loose absolute envelope of all arithmetic terms bounds cancellation.
    lengths=(np.abs(points[other])+np.abs(points[j]))*(2*np.abs(p)+np.abs(points[other])+np.abs(points[j]))
    fuzz=np.abs(lengths*w).sum(1)*2**-43
    if np.any(vec>fuzz):
        return False
    return all(dot_sign_exact(p,points[j],points[i],w)<=0 for i in other[np.abs(vec)<=fuzz])


def nearest_closed(points,p,wu,group):
    distant=np.square(points-p)@(np.asarray(wu)[group]/WSCALE)
    gate=np.min(distant)+2**-36*(1+np.max(distant))
    return [int(j) for j in np.flatnonzero(distant<=gate) if exact_cell(points,int(j),p,wu,group)]


def upper_bound(data,p,wu,j):
    points=data['points']; lo,hi=data['box']
    w=unpack_weights(wu,data['counts'],data['w_bounds'])
    dweights=w[data['group']]
    if (np.asarray(p).shape!=(32,) or np.any(p<lo) or np.any(p>hi) or not np.isfinite(p).all()
            or j is not None and not exact_cell(points,j,p,wu,data['group'])):
        raise ValueError('Upper primal is outside box or the exact closed cell')
    a,b=data['e']
    if not len(a):
        return 0.
    h,m=pair_coeff(points,a,b)
    z=np.max((m-h*p)@dweights)
    scale=max(np.max(abs(points)),np.max(abs(lo)),np.max(abs(hi)))
    guard=max(3e-8,2**-36*(1+scale))
    return float(max(0,z+guard))


def greedy_budget(cost,counts,bounds):
    c=np.asarray(cost)
    lo,hi=bounds
    budget=np.full(len(c),lo,dtype=c.dtype)
    room=np.asarray(32.0-counts.sum()*lo,dtype=c.dtype)
    for j in np.argsort(c/counts,kind='stable'):
        used=min(room,counts[j]*(hi-lo))
        budget[j]+=used/counts[j]
        room-=used
    if abs(room)>1e-11:
        raise ValueError('Invalid 32-coordinate weight budget')
    return (c*budget).sum()


def dual_items(data,cert,j):
    active=np.asarray(cert['e'],dtype=int); coeffs=np.asarray(cert['lambda_u'],dtype=np.int64)
    low,high=data['box']
    a,b=data['e']; x=np.asarray(cert['j'],dtype=int); gamma=np.asarray(cert['gamma'],dtype=float)
    if (len(active)!=len(coeffs) or len(x)!=len(gamma) or (coeffs<=0).any()
            or any(type(y) is not int for y in cert['lambda_u'])
            or (coeffs>LSCALE).any() or sum(map(int,coeffs))>LSCALE or len(set(active))!=len(active)
            or np.any(active<0) or np.any(active>=len(a)) or np.any(gamma<=0) or not np.isfinite(gamma).all()
            or len(set(x))!=len(x)):
        raise ValueError('Dual masses or sparse original preference supports are invalid')
    if len(x) and (j is None or not set(x).issubset(set(competitors(data['points'],j)))):
        raise ValueError('Dual Voronoi support contains a nonexistent or duplicated cell inequality')
    return a[active],b[active],coeffs,x,gamma


def dual_bound(data,cert,j):
    a,b,lam,x,gamma=dual_items(data,cert,j)
    points=data['points'].astype(np.longdouble)
    lo,hi=(np.asarray(v,dtype=np.longdouble) for v in data['box'])
    asym=np.zeros(32,dtype=np.longdouble)
    offset=asym.copy()
    weights=np.r_[lam.astype(np.longdouble)/LSCALE,gamma.astype(np.longdouble)]
    if len(weights):
        a=np.r_[a,np.full(len(x),j if j is not None else 0,dtype=int)]
        b=np.r_[b,x]
        h,m=pair_coeff(points,a,b)
        asym=np.sum(weights[:,None]*h,axis=0)
        offset=np.sum(weights[:,None]*m,axis=0)
    c=offset-np.maximum(lo*asym,hi*asym)
    grouped=np.asarray([c[data['group']==g].sum() for g in range(len(data['counts']))])
    minimum=greedy_budget(grouped,data['counts'],data['w_bounds'])
    scale=max(np.max(abs(points)),np.max(abs(lo)),np.max(abs(hi)))
    # Applies to the actual retained coefficients; large gamma yields a wider, safe interval.
    guard=max(3e-8,2**-39*(1+len(weights))*(1+np.sum(gamma,dtype=np.longdouble))*(1+scale))
    return float(max(0,minimum-guard))


def load_inputs():
    jobs,info=load_design()
    original=load_json(DISCRETE/'summary.json')
    verified=load_json(DISCRETE/'verified.json')
    if (verified['status']!='PASS_ALL_FINITE_COMMAND_CERTIFICATES_REPLAYED'
            or verified['source_summary_sha256']!=sha(DISCRETE/'summary.json')
            or original['per_scene_sha256']!=sha(DISCRETE/'per-scene.jsonl')
            or original['input_design']['sources_sha256']!=info['sources_sha256']
            or original['registered_adaptive_scenes']!=512 or len(original['registered_adaptive_pair_ids'])!=256):
        raise ValueError('Discrete diagnostic reference does not match original TRAIN panel')
    pairs=set(original['registered_adaptive_pair_ids'])
    old={}
    for line in (DISCRETE/'per-scene.jsonl').open():
        r=json.loads(line)
        old[r['row'],r['version'],r['mode']]=('excluded' if r['strict_high_excluded'] else
                  'compatible' if r['high_compatible_at_tolerance'] else 'unresolved')
    with np.load(MENU/'TRAIN.npz',allow_pickle=False) as menu:
        logs=menu['logs']
        for job in jobs:
            job['log']=str(logs[job['row']])
    return jobs,info,pairs,old


def shard_jobs(jobs,pairs,shard,shards,smoke,scale):
    by=defaultdict(list)
    for job in jobs:
        by[job['pair_id']].append(job)
    ids=sorted(by)
    if any(len(rows)!=2 for rows in by.values()):
        raise ValueError('Broken pair boundary')
    if smoke:
        ids=sorted(pairs)
        ids=[ids[i] for i in np.linspace(0,len(ids)-1,smoke,dtype=int)]
    parts=np.array_split(np.asarray(ids),shards)[shard]
    for i in parts:
        for job in by[i]:
            yield job,MODES if scale=='all' or i in pairs else ('fixed',)


def clauses(data):
    q=data['q']; high=q>=q.max()-HIGH
    return {'high':np.flatnonzero(high).tolist(),'low':np.flatnonzero(~high).tolist()}

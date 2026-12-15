"""Recompute the physical-cell certificate and tabulate witness returns from the frozen arrays."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import gzip
import hashlib
import json
from pathlib import Path
import numpy as np

import interval_witness as ivm
from portable_algebra import Objective, expanded_box, physical_system, verified_bound

ROOT=Path(__file__).resolve().parent
DATA=None

def load(p): return json.loads(p.read_bytes())

def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def init():
    global DATA
    with np.load(ROOT/'inputs.npz',allow_pickle=False) as archive:DATA={k:archive[k] for k in archive.files}
    ivm.setup()

def coordinates(bits):return np.asarray(bits,dtype='<u4').view('<f4')

def verify_record(rec):
    n=rec['index'];aux=DATA['aux'][n];h=DATA['prelinear'][n];ids=DATA['ids'][n];points=DATA['bank_points'][ids]
    if not ivm.verify_rank(h,rec['rank']):raise ArithmeticError('Final layer cannot realize the stored logits')
    speeds=physical_system(aux[16]);limits=tuple(np.asarray(x,dtype=np.float64) for x in expanded_box());rows=[]
    for col,v in enumerate(('v1','v2')):
        p=rec['versions'][v];q=DATA['scores'][n,:,col];high=np.flatnonzero(q>=q.max()-.05).tolist()
        if sorted(x['index'] for x in p['cells'])!=high:raise ValueError('Missing near-best cell')
        hard=p['hard_edges'];obj=Objective(points,q,'hard16_regression',hard);low=[];wide=[]
        for x in p['cells']:
            i=x['index'];base=x['box'];new=x['physical'];ref=verified_bound(obj,i,base,speeds,prior=True);rb=float(np.nextafter(float(ref),-np.inf));wide.append(rb)
            is_empty=new.get('type')=='empty';bounded=ref if new.get('type')=='prior' else verified_bound(obj,i,new,speeds)
            if is_empty:
                if bounded<=0:raise ArithmeticError('Invalid strict separator')
            else:low.append(max(rb,min(float(new['lower']),float(np.nextafter(float(bounded),-np.inf)))))
        R,_=ivm.integrate(aux,coordinates(p['R_logits']));U,_=ivm.integrate(aux,coordinates(p['U_logits']))
        if not ivm.box_check(R,limits) or not ivm.box_check(U,limits) or ivm.high_cell(R,points,high) is None:
            raise ArithmeticError('A real witness is outside the domain or has no high nearest site')
        upper=ivm.enclosure(ivm.regression_loss(U,ivm.prepare_objective(points,q,hard)))[1]
        if not low or upper!=p['upper']:raise ArithmeticError('Attainable loss or nonempty reachable cell changed')
        direct=DATA['witness_returns'][n,:,col];near=DATA['nearest_returns'][n,:,col]
        w,t=min(wide)>upper+.001,min(low)>upper+.001
        if w and not t:raise ArithmeticError('Adding physical constraints weakened the result')
        rows.append((v,w,t,float(direct[0]-direct[1]),float(near[0]-near[1])))
    return rows

def shard(name):
    rows=[]
    with gzip.open(ROOT/name,'rt') as stream:
        for line in stream:rows.extend(verify_record(json.loads(line)))
    return rows

def main(workers):
    manifest=load(ROOT/'manifest.json')
    if any(digest(ROOT/name)!=hashed for name,hashed in manifest['sha256'].items()): raise ValueError('Invalid artifact content digest')
    shards=manifest['shards']
    if workers==1:
        init();values=list(map(shard,shards))
    else:
        with ProcessPoolExecutor(workers,initializer=init) as pool:values=list(pool.map(shard,shards))
    rows=[row for chunk in values for row in chunk];result={}
    for v in ('v1','v2'):
        matches=[r for r in rows if r[0]==v]; certified=[r for r in matches if r[2]]
        result[v]={'reachable':len(matches),'coordinate_box_exclusions':sum(bool(r[1]) for r in matches),'physical_exclusions':len(certified),
                   'native_difference_among_certified_pp':float(np.mean([r[3] for r in certified])) if certified else None,
                   'neighbor_difference_among_certified_pp':float(np.mean([r[4] for r in certified])) if certified else None,
                   'replay_win_tie_loss':[sum(int(np.sign(r[3])==s) for r in certified) for s in (1,0,-1)]}
    print(json.dumps(result,indent=2),flush=True)
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--workers',type=int,default=1);a=p.parse_args();main(a.workers)

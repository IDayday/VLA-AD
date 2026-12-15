"""Blind cross-menu compatibility via explicit witnesses and exhaustive disjunction certificates."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import gzip
import json
import os
from pathlib import Path
import subprocess
import sys
from time import monotonic
from uuid import uuid4
import warnings

import numpy as np
from scipy.optimize import OptimizeWarning, linprog

from cross_menu_data import (BLIND, CELLS, EPS, GEOM, LSCALE, MODES, TASK, box,
        combos, constraints, e_input, finite_sites, layout, legal, lock, own,
        plane, prepare_one, read, save, sha, solver_bound, witness_at)
from heldout_action import geometry


def lp(xyz,groups,choice,j):
    rows=constraints(xyz,groups,choice,j)
    lo,hi=box(); mid=(lo+hi)*.5; rad=(hi-lo)*.5
    empty={'choice':list(choice),'status':'unresolved','best_checked_dual_lower':0.}
    if not len(rows):
        return {'choice':list(choice),'z':mid.tolist(),'kind':'all_tautologies'},None
    h,m=plane(xyz,rows)
    c=np.r_[np.zeros(32),1.]
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore',category=OptimizeWarning,message='Unrecognized options detected.*')
        s=linprog(c,A_ub=np.column_stack((-h*rad,-np.ones(len(h)))),b_ub=-m+h@mid,
                  bounds=[(-1.,1.)]*32+[(None,None)],method='highs',
                  options={'threads':1,'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9})
    if not s.success:
        return None,{**empty,'solver_status':int(s.status)}
    z=np.clip(mid+rad*s.x[:-1],lo,hi)
    if legal(xyz,z,groups,choice,j):
        return {'choice':list(choice),'z':z.tolist(),'kind':'lp'},None
    if s.fun<=EPS:
        # Find a numerically strict witness if the LP optimum lies on its cell boundary.
        for pivot in [xyz[32+j],mid,*[xyz[i] for i in choice]]:
            for mass in (1e-10,1e-8,1e-6,1e-4):
                mix=np.clip(z+mass*(pivot-z),lo,hi)
                if legal(xyz,mix,groups,choice,j):
                    return {'choice':list(choice),'z':mix.tolist(),'kind':'lp_inward_repair'},None
    lam=np.maximum(-s.ineqlin.marginals,0)
    units=np.floor(lam/max(1.,lam.sum())*LSCALE).astype(np.int64)
    while sum(map(int,units))>LSCALE:
        units[units.argmax()]-=1
    at=np.flatnonzero(units)
    lower=solver_bound(xyz,rows,at,units[at])
    proof={'choice':list(choice),'status':'excluded' if lower>EPS else 'unresolved',
           'dual_rows':at.tolist(),'dual_units':units[at].tolist(),'best_checked_dual_lower':lower,
           'solver_objective':float(s.fun)}
    return None,proof


def extras(xyz,groups,finite):
    w={k:dict(v) for k,v in finite.items()}
    lo,hi=box()
    mid=(lo+hi)*.5
    sites=[mid]
    for j in range(32):
        if j in w:
            continue
        d=xyz[32+j]
        best=[hs[int(np.square(xyz[hs]-d).sum(1).argmin())] for hs,_ in groups]
        pivots=[xyz[i] for i in best]
        pivots.append(np.mean(pivots,axis=0))
        sites.extend(np.clip(d+v*(c-d),lo,hi) for c in pivots for v in (.25,.5,.75))
    for p in sites:
        if len(w)==32:
            break
        r=witness_at(xyz,p,groups)
        if r:
            choice,ids=r
            for j in ids:
                w.setdefault(j,{'choice':choice,'z':p.tolist(),'kind':'deterministic_point'})
    return w


def solve_menu(xyz,groups,finite_only=False):
    fixed=finite_sites(xyz,groups)
    if finite_only:
        return {'finite':sorted(fixed),'finite_witness_sites':{str(j):x['center_slot'] for j,x in fixed.items()},
                'continuous':None,'lp_calls':0,'high_witness_combinations':len(combos(groups))}
    proved=extras(xyz,groups,fixed)
    solved=[]
    ct=0
    candidates=combos(groups)
    for j,p in enumerate(xyz[32:]):
        if j in proved:
            solved.append({'decision':j,'status':'feasible','witness':proved[j]})
            continue
        attempted=[]
        # The best geometric witnesses tend to succeed earliest. All combinations are required for exclusion.
        order=sorted(candidates,key=lambda c:(sum(np.square(p-xyz[k]).sum() for k in c),c))
        for choice in order:
            ct+=1
            w,proof=lp(xyz,groups,choice,j)
            if w is not None:
                solved.append({'decision':j,'status':'feasible','witness':w})
                break
            attempted.append(proof)
        else:
            out=all(r['status']=='excluded' for r in attempted)
            solved.append({'decision':j,'status':'excluded' if out else 'unresolved','combinations':attempted})
    return {'finite':sorted(fixed),'finite_witness_sites':{str(j):x['center_slot'] for j,x in fixed.items()},
            'continuous':solved,'lp_calls':ct,'high_witness_combinations':len(candidates)}


def solve_one(row,cell,finite_only=False):
    xyz,groups=prepare_one(row,cell)
    result={key:solve_menu(xyz,groups[key],finite_only) for key in MODES}
    anchor=int(np.argmax(row['eq']))
    q=np.square(xyz[32:]-xyz[anchor]).sum(1)
    from cross_menu_data import compare
    close=[int(j) for j in np.flatnonzero(q<=q.min()+2**-37*(1+q.max()))
           if compare(xyz,xyz[anchor],32+j,np.arange(32,64))]
    return {'row':int(row['rows']),'pair_id':int(row['pair_id']),'eid':row['eid'].tolist(),
            'did':row['did'].tolist(),'point_choice':{'e_slot':anchor,'all_d_ties':close,'fixed_d':min(close)},
            'constant_E':bool(np.ptp(row['eq'])==0),
            'modes':result}


def cell_worker(args):
    root=own(args.out); dest=root/f'{args.cell}.jsonl.gz'
    _,_,g=geometry(GEOM); layout_receipt=read(root/'layout.json')
    pops=np.flatnonzero(np.isin(g['pair_id'],layout_receipt['pairs']))
    if args.cell not in CELLS or g['rows'][pops].tolist()!=layout_receipt['rows'] or layout_receipt['lock_sha256']!=lock():
        raise ValueError('Frozen layout changed')
    evidence=BLIND/args.cell/'evidence/evidence.npz'
    if sha(evidence)!=layout_receipt['input_sha256'][args.cell]:
        raise ValueError('The only allowed E evidence changed')
    data=e_input(evidence,args.cell,pops,g)
    start=monotonic()
    lp_count=0
    tmp=dest.with_name(f'.{dest.name}-{uuid4().hex}')
    with gzip.open(tmp,'xt',compresslevel=4) as stream:
        for i in range(len(pops)):
            row=solve_one({k:v[i] for k,v in data.items()},args.cell,layout_receipt['finite_only'])
            lp_count+=sum(x['lp_calls'] for x in row['modes'].values())
            stream.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n')
    os.link(tmp,dest)
    tmp.unlink()
    save(root/f'{args.cell}.json',{'status':'E_ONLY_COMPATIBILITY_SEALED','cell':args.cell,
          'scenes':len(pops),'native_D_label_reads':0,'layout_sha256':sha(root/'layout.json'),
          'blind_data_sha256':sha(dest),'cell_evidence_sha256':sha(evidence),'lp_calls':lp_count,'wall_s':monotonic()-start,
          'solver_sha256':sha(Path(__file__))})
    print(args.cell,len(pops),lp_count,flush=True)


def shard(args):
    lock()
    root=own(args.out)/f'shard{args.shard:03d}'
    if not 0<=args.shard<args.shards or not 1<=args.workers<=min(8,len(os.sched_getaffinity(0))):
        raise ValueError('Invalid shard or CPU worker count')
    root.mkdir(parents=True,exist_ok=False)
    g,gr,paths,pairs,picks=layout(args.shard,args.shards,args.smoke_pairs,args.finite_only)
    save(root/'layout.json',{'status':'FROZEN_SHARD_GEOMETRY','split':'TRAIN','pairs':pairs.tolist(),
           'rows':g['rows'][picks].tolist(),'shard':args.shard,'shards':args.shards,'smoke_pairs':args.smoke_pairs,
           'finite_only':args.finite_only,'lock_sha256':lock(),'old_blind_sha256':sha(BLIND/'complete.json'),
           'input_sha256':{key:sha(paths[key][0]) for key in CELLS}})
    def one(cell):
        subprocess.run([sys.executable,'-B',str(Path(__file__)),'cell','--out',str(root),'--cell',cell],
                        cwd=TASK,check=True)
    with ThreadPoolExecutor(args.workers) as pool:
        list(pool.map(one,CELLS))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='op',required=True)
    a=sub.add_parser('predict')
    a.add_argument('--out',type=Path,required=True)
    a.add_argument('--shard',type=int,default=0)
    a.add_argument('--shards',type=int,default=1)
    a.add_argument('--workers',type=int,default=8)
    a.add_argument('--smoke-pairs',type=int,choices=(1,2))
    a.add_argument('--finite-only',action='store_true')
    b=sub.add_parser('cell')
    b.add_argument('--out',type=Path,required=True)
    b.add_argument('--cell',choices=CELLS,required=True)
    a=p.parse_args()
    (shard if a.op=='predict' else cell_worker)(a)


if __name__=='__main__':
    main()

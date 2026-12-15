"""Optimize continuous ranking error in a box and each closed nearest-action cell."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
import os
from pathlib import Path
from time import monotonic
from uuid import uuid4
import warnings

import numpy as np
from scipy.optimize import linprog, OptimizeWarning

from continuous_ranking_cell_data import (LSCALE, MODES, OPT_TOL, PROTOCOLS, TASK, TOL,
        clauses, competitors, dual_bound, exact_cell, load_inputs, locked, nearest_closed,
        pair_coeff, primal_plan, quantize_weights, sha, shard_jobs, unpack_weights, upper_bound)


def local(p):
    path=Path(p).resolve()
    if any(path.is_relative_to(TASK/folder) and path.parent!=path for folder in ('runtime','results','records')):
        return path
    raise ValueError('Choose a project-local work location')


def linear(objective, **kwargs):
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore',category=OptimizeWarning,message='Unrecognized options detected.*')
        return linprog(objective,method='highs',options={'threads':1,'primal_feasibility_tolerance':1e-9,
                       'dual_feasibility_tolerance':1e-9},**kwargs)


def dual_raw(e,lam,j,gamma):
    lam=np.maximum(np.asarray(lam),0)
    scale=max(1.,lam.sum())
    unit=np.floor(lam/scale*LSCALE).astype(np.int64)
    while sum(map(int,unit))>LSCALE:
        unit[np.argmax(unit)]-=1
    gamma=np.maximum(np.asarray(gamma),0)
    return {'e':np.asarray(e)[unit>0].tolist(),'lambda_u':unit[unit>0].tolist(),
            'j':np.asarray(j)[gamma>0].tolist(),'gamma':gamma[gamma>0].tolist()}


class Solver:
    def __init__(self,data):
        self.data=data
        self.points=data['points']
        self.mode=data['mode']
        self.group=data['group']
        self.counts=data['counts']
        self.wbounds=data['w_bounds']
        self.lo,self.hi=data['box']
        self.center=(self.lo+self.hi)/2
        self.rad=(self.hi-self.lo)/2
        self.size=32+len(self.counts)+1
        self.mapping=np.eye(len(self.counts))[self.group]
        h,m=pair_coeff(self.points,*data['e'])
        self.pref=self.rhs(h,m,z_coeff=-1.)
        self.fixed=self.mode=='fixed'
        self.attachment=np.r_[np.zeros(32),self.counts,0.][None,:]
        self.boxrows=np.vstack((np.column_stack((np.eye(32),-self.mapping,np.zeros(32))),
                                np.column_stack((-np.eye(32),-self.mapping,np.zeros(32)))))
        self.n_lp=0

    def rhs(self,h,m,z_coeff):
        return np.column_stack((-h*self.rad,(m-h*self.center)@self.mapping,
                                np.full(len(h),z_coeff)))

    def lp(self,a):
        self.n_lp+=1
        if self.fixed:
            return linear(np.r_[np.zeros(32),1.],A_ub=a[:,np.r_[0:32,33]],b_ub=-a[:,32],
                          bounds=[(-1.,1.)]*32+[(0.,None)])
        return linear(np.r_[np.zeros(self.size-1),1.],A_ub=np.concatenate((a,self.boxrows)),
                      b_ub=np.zeros(len(a)+64),A_eq=self.attachment,b_eq=[32.],
                      bounds=[(None,None)]*32+[self.wbounds]*len(self.counts)+[(0.,None)])

    def canonical(self,sol,j):
        w=quantize_weights(np.ones(1) if self.fixed else sol.x[32:-1],self.counts,self.wbounds)
        weights=unpack_weights(w,self.counts,self.wbounds)
        p=np.clip(self.center+self.rad*sol.x[:32]/weights[self.group],self.lo,self.hi)
        if j is None or exact_cell(self.points,j,p,w,self.group):
            return p,w,0.
        home=self.points[j]
        if np.any(home<self.lo) or np.any(home>self.hi):
            return None,None,None
        # At positive weights the in-box prototype is strictly inside each distinct comparison.
        for a in (1e-9,1e-8,1e-7,1e-6,1e-5,1e-4,1e-3,.01,.1,.5,1.):
            u=np.clip(p+a*(home-p),self.lo,self.hi)
            if exact_cell(self.points,j,u,w,self.group):
                return u,w,a
        return None,None,None

    def record(self,j,dual,p,w,a,status,raw=None):
        lower=dual_bound(self.data,dual,j)
        if p is None:
            upper=None
            primal=None
        else:
            upper=upper_bound(self.data,p,w,j)
            weights=unpack_weights(w,self.counts,self.wbounds)
            primal={'p':p.tolist(),'w_units':w.tolist(),'t':(p*weights[self.group]).tolist(),
                    'repaired_toward_prototype':a}
            if lower>upper+1e-12:
                raise ArithmeticError(f'Invalid certificate interval {lower} > {upper}')
        return {'index':j,'status':status,'lower':lower,'upper':upper,'primal':primal,
                'dual':dual,'lp_raw_objective':raw,'nearest_closed_on_primal':nearest_closed(self.points,p,w,self.group) if p is not None else []}

    def solve(self,j=None,global_proof=None):
        left,right=self.data['e']
        e=np.arange(len(left),dtype=int)
        others=np.array([],dtype=int) if j is None else competitors(self.points,j)
        cell_h,cell_m=pair_coeff(self.points,np.full(len(others),0 if j is None else j,dtype=int),others)
        cell=self.rhs(cell_h,cell_m,0.)
        empty=dual_raw([],[],[],[])
        if j is None and not len(e):
            w=quantize_weights(np.ones(len(self.counts)),self.counts,self.wbounds)
            return self.record(j,empty,self.center,w,0.,'no_edges')
        if j is not None:
            p=self.points[j]
            if not len(e) and np.all((p>=self.lo)&(p<=self.hi)):
                w=quantize_weights(np.ones(len(self.counts)),self.counts,self.wbounds)
                return self.record(j,empty,p,w,1.,'no_edges_prototype')
        if global_proof is not None and len(e)>96:
            pg=global_proof['primal']
            weights=unpack_weights(pg['w_units'],self.counts,self.wbounds)
            coord=np.asarray(pg['p'])
            hu,mu=pair_coeff(self.points,left,right)
            pressure=(mu-hu*coord)@weights[self.group]
            choice=np.argsort(-pressure,kind='stable')[:32]
            active=np.unique(np.r_[choice,np.asarray(global_proof['dual']['e'],dtype=int)])
        else:
            active=e
        tries=0
        while True:
            s=self.lp(np.concatenate((self.pref[active],cell)))
            if not s.success:
                if j is None:
                    raise ArithmeticError(f'Global box minimax rejected: {s.message}')
                if s.status==2:
                    return self.empty_cell(j,others,cell,s.message)
                return self.record(j,empty,None,None,None,'lp_unresolved')
            x=np.r_[s.x[:32],1.,s.x[-1]] if self.fixed else s.x
            errors=self.pref@x
            missed=np.setdiff1d(np.argsort(-errors,kind='stable'),active,assume_unique=True)
            missed=missed[errors[missed]>1e-8]
            if len(missed):
                # Add the most violated inactive preference rows, retaining all cell rows.
                add=missed[np.argsort(-errors[missed],kind='stable')][:32]
                active=np.unique(np.r_[active,add]) if tries<8 else e
                tries+=1
            else:
                break
        raw=-s.ineqlin.marginals
        dual=dual_raw(active,raw[:len(active)],others,raw[len(active):len(active)+len(others)])
        p,w,a=self.canonical(s,j)
        status='lp_certificate' if p is not None else 'no_checked_primal'
        record=self.record(j,dual,p,w,a,status,float(s.fun))
        if record['upper'] is not None and record['upper']-record['lower']>OPT_TOL:
            record['status']='wide_certified_interval'
        return record

    def empty_cell(self,j,others,cell,message):
        relax=cell.copy()
        relax[:,-1]=-1
        result=self.lp(relax)
        cert=dual_raw([],[],others,-result.ineqlin.marginals[:len(others)]) if result.success else dual_raw([],[],[],[])
        proof=self.record(j,cert,None,None,None,'empty_numerically_unresolved',
                          float(result.fun) if result.success else None)
        if proof['lower']>0:
            proof['status']='empty_certified'
        else:
            # Its gamma combination is not a positive emptiness proof, so retain only the zero lower bound.
            proof=self.record(j,dual_raw([],[],[],[]),None,None,None,'empty_numerically_unresolved')
        proof['lp_message']=message
        return proof

    def global_reuse(self,j,proof):
        p=np.asarray(proof['primal']['p'])
        w=np.asarray(proof['primal']['w_units'],dtype=np.int64)
        r=self.record(j,proof['dual'],p,w,0.,'global_primal_in_cell')
        return r


def solve_scene(data):
    solver=Solver(data)
    global_opt=solver.solve()
    if global_opt['primal'] is None or global_opt['upper'] is None:
        raise RuntimeError('Global continuous optimum requires a certified feasible upper point')
    nearest=global_opt['nearest_closed_on_primal']
    if not nearest:
        raise ArithmeticError('A finite Voronoi partition must include the global primal')
    p=np.asarray(global_opt['primal']['p'])
    w=unpack_weights(global_opt['primal']['w_units'],data['counts'],data['w_bounds'])[data['group']]
    dist=(np.square(data['points']-p)@w)
    cls=clauses(data)
    out={}
    for side,items in cls.items():
        solved=[]
        order=sorted(items,key=lambda j:(j not in nearest,dist[j],j))
        for j in order:
            if j in nearest and global_opt['upper']-global_opt['lower']<=TOL:
                current=solver.global_reuse(j,global_opt)
            else:
                current=solver.solve(j,global_opt)
            solved.append(current)
            if current['upper'] is not None and current['upper']-global_opt['lower']<=TOL:
                break
        out[side]={'size':len(items),'evaluated':solved,'unevaluated_slots':sorted(set(items)-{r['index'] for r in solved})}
    return {'global':global_opt,'classes':out,'lp_calls':solver.n_lp,'pref_edges':len(data['e'][0]),
            'degenerate_pref_edges':data['removed'],'exact_duplicate_coordinate_actions':len(data['points'])-len(np.unique(data['points'],axis=0)),
            'reward_constant':bool(np.ptp(data['q'])==0),
            'out_of_box_action_slots':np.flatnonzero(np.any((data['points']<data['box'][0])|(data['points']>data['box'][1]),axis=1)).tolist(),
            'max_reward':float(data['q'].max()),'cross_class_global_primal_tie':bool(set(nearest)&set(cls['high']) and set(nearest)&set(cls['low']))}


def compute(payload):
    job,modes=payload
    start=monotonic()
    rows=[]
    for version in PROTOCOLS:
        for mode in modes:
            data=primal_plan(job['points'],job['scores'][version],mode)
            row=solve_scene(data)
            rows.append({'row':job['row'],'token':job['token'],'session':job['session'],'pair_id':job['pair_id'],'log':job['log'],
                         'protocol':version,'mode':mode,'action_ids':job['ids'].tolist(),**row})
    return rows,monotonic()-start


def run(args):
    lock=locked()
    out=local(args.out);out.mkdir(parents=True,exist_ok=True)
    if not 1<=args.workers<=len(os.sched_getaffinity(0)) or not 0<=args.shard<args.shards:
        raise ValueError('Invalid CPU worker count or shard number')
    jobs,design,pairs,_=load_inputs()
    items=list(shard_jobs(jobs,pairs,args.shard,args.shards,args.smoke_pairs,args.adaptive))
    if not items:
        raise ValueError('Nobody assigned to this shard')
    result=out/f'shard{args.shard:03d}.jsonl.gz'
    if result.exists():
        raise FileExistsError(result)
    part=result.with_name(f'.{result.name}-{uuid4().hex}')
    start=monotonic()
    settings={'shard':args.shard,'shards':args.shards,'smoke_pairs':args.smoke_pairs,'adaptive':args.adaptive,
              'contract_sha256':lock,'population':'TRAIN','design_sha256':design['sources_sha256'],
              'source_sha256':{f:sha(TASK/'src'/f) for f in ('continuous_ranking_cell.py','continuous_ranking_cell_data.py')}}
    scenes,certs,cpu,lp=0,0,0.,0
    def pack(iterator,handle):
        nonlocal scenes,certs,cpu,lp
        for rows,elapsed in iterator:
            cpu+=elapsed
            scenes+=1
            for r in rows:
                handle.write(json.dumps(r,ensure_ascii=False,separators=(',',':'),allow_nan=False)+'\n')
                certs+=1
                lp+=r['lp_calls']
            if scenes%32==0:
                print(f'Shard {args.shard}: {scenes}/{len(items)} TRAIN scenes',flush=True)
    with gzip.open(part,'wt',encoding='utf-8',compresslevel=4) as file:
        if args.workers==1:
            pack(map(compute,items),file)
        else:
            with ProcessPoolExecutor(args.workers) as pool:
                pack(pool.map(compute,items,chunksize=2),file)
    try:
        os.link(part,result)
    finally:
        part.unlink()
    manifest=out/f'shard{args.shard:03d}.json'
    with manifest.open('x') as file:
        json.dump({**settings,'status':'computed_requires_independent_replay','scenes':scenes,'objective_rows':certs,
                   'certificates_sha256':sha(result),'wall_s':monotonic()-start,'worker_core_s':cpu,'lp_calls':lp},file,indent=2)
    print(f'{manifest}: {scenes} scenes, {certs} objectives, {lp} LPs',flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--shards',type=int,default=1)
    p.add_argument('--shard',type=int,default=0)
    p.add_argument('--workers',type=int,default=12)
    p.add_argument('--adaptive',choices=('registered512','all'),default='registered512')
    p.add_argument('--smoke-pairs',type=int,choices=(1,2,3,4))
    a=p.parse_args()
    run(a)


if __name__=='__main__':
    main()

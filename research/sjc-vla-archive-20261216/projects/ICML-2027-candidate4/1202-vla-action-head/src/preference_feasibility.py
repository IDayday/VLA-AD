"""Certify when observed simulator rankings cannot all be encoded by a single physical ideal point."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import warnings

import numpy as np
from scipy import __version__ as scipy_version
from scipy.optimize import linprog, OptimizeWarning


def coordinates(plan):
    p=np.asarray(plan,dtype=np.float64)
    x,y,yaw=np.moveaxis(p,-1,0)
    return np.stack((x/5,y/2,1.5*np.sin(yaw),1.5*(np.cos(yaw)-1)),-1).reshape(len(p),-1)/np.sqrt(8.)


def physical_box(max_speed):
    # Every trajectory emitted by the studied decoder travels at <= max_speed m/s.
    # Omitting acceleration, yaw coupling and dynamics only enlarges this relaxation.
    t=.5*np.arange(1,9);nn=max_speed*t
    low=np.stack((-nn/5,-nn/2,np.full(8,-1.5),np.full(8,-3.)),-1).ravel()/np.sqrt(8.)
    high=np.stack((nn/5,nn/2,np.full(8,1.5),np.zeros(8)),-1).ravel()/np.sqrt(8.)
    return low,high


def constraints(phi,val,threshold,high_only,margin):
    a,b=np.triu_indices(len(val),1);g=val[a]-val[b]
    keep=np.abs(g)>=threshold
    if high_only=='top1':
        best=int(np.argmax(val));keep &= (a==best)|(b==best)
    elif high_only:keep &= np.maximum(val[a],val[b])>=np.max(val)-.05
    a,b,g=a[keep],b[keep],g[keep];better=np.where(g>=0,a,b);worse=np.where(g>=0,b,a)
    v=phi[better]-phi[worse];length=np.linalg.norm(v,axis=1);valid=length>1.e-9
    h=v[valid]/length[valid,None];mid=.5*(phi[better[valid]]+phi[worse[valid]])
    requires=(h*mid).sum(1)+margin*length[valid];return h,requires,better[valid],worse[valid]


def solve(phi,val,threshold,high_only,margin,low,high,limit=None,seed=0):
    H,b,preferred,other=constraints(phi,val,threshold,high_only,margin)
    if limit is not None and len(H)>limit:
        pick=np.random.default_rng(seed).choice(len(H),limit,replace=False);H,b,preferred,other=(v[pick] for v in (H,b,preferred,other))
    if not len(H):return dict(edges=0,slack=0.,dual_lower=0.,certified=False,support=0),None
    # Minimize worst deficit. After centering at the midpoint of the physical box,
    # scaling each variable to [-1,1] improves conditioning without changing the problem.
    center=(low+high)/2;radius=(high-low)/2;dimension=len(center)
    matrix=np.column_stack((-H*radius[None],-np.ones(len(H))))
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore',category=OptimizeWarning,message='Unrecognized options detected.*')
        sol=linprog(np.r_[np.zeros(dimension),1.],A_ub=matrix,b_ub=H@center-b,bounds=[(-1.,1.)]*dimension+[(None,None)],method='highs',options={'threads':1,'dual_feasibility_tolerance':1e-8,'primal_feasibility_tolerance':1e-8})
    if not sol.success:raise RuntimeError(sol.message)
    lam=np.maximum(-sol.ineqlin.marginals,0.);total=lam.sum();bound=0.;proof=None
    if total>1.e-9:
        lam/=total;normal=lam@H
        # For any p in the original box, max_i(b_i-H_i p) >= lam.b - sup_p (lam.H)p.
        bound=float(lam@b - np.maximum(normal*low,normal*high).sum())
        if bound>1.e-5:
            active=np.flatnonzero(lam>1.e-10)
            proof=dict(weight=lam[active].tolist(),preferred=preferred[active].tolist(),other=other[active].tolist(),dual_lower=bound)
    if bound>sol.fun+1.e-5:raise ArithmeticError('Dual certificate exceeds primal optimum')
    if sol.fun>1.e-4 and bound<sol.fun-2.e-5:raise ArithmeticError('Certificate does not recover observed positive slack')
    record=dict(edges=len(H),slack=float(sol.fun),dual_lower=bound,certified=bool(bound>1.e-5),support=int((lam>1.e-8).sum()))
    return record,proof


def analyze(payload):
    row,token,pair_id,session,poses,gt,q1,q2,seed=payload
    rng=np.random.default_rng(seed);order=rng.permutation(len(poses));phi=coordinates(poses)[order];gt=coordinates(gt[None])[0];q1=q1[order];q2=q2[order]
    low,high=physical_box(38.)
    qideal=-np.linalg.norm(phi-gt,axis=1)**2
    # Keep all synthetic comparisons whose margin exceeds the 50th percentile of real action gaps.
    # Exact distance-induced preferences must be feasible for this GT whenever the GT is in the generous box.
    permuted=rng.permutation(q1);qideal=(qideal-qideal.min())/max(1e-10,np.ptp(qideal));records=[];certificate=None
    for size in [8,16,32,64]:
        states=[('v1_all',q1,False,0.),('v2_all',q2,False,0.),('permuted',permuted,False,0.),('ideal',qideal,False,0.)]
        if size==64:states.extend([('v1_top',q1,True,0.),('v2_top',q2,True,0.),('top1',q1,'top1',0.),('v1_count_matched_all',q1,False,0.),('v2_count_matched_all',q2,False,0.),('v1_positive_margin',q1,False,.05),('v2_positive_margin',q2,False,.05)])
        for method,val,high_only,margin in states:
            limit=(len(constraints(phi[:size],val[:size],.15,True,0.)[1]) if 'count_matched_all' in method else None)
            rec,proof=solve(phi[:size],val[:size],.15,high_only,margin,low,high,limit=limit,seed=seed+113*size)
            if method=='top1' and np.all(phi[np.argmax(val)]>=low) and np.all(phi[np.argmax(val)]<=high) and rec['certified']:raise ArithmeticError('Highest-scoring action excluded from its own Voronoi cell')
            rec.update(row=row,token=token,session=session,pair_id=pair_id,size=size,method=method);records.append(rec)
            if method=='ideal' and np.all(gt>=low) and np.all(gt<=high) and rec['certified']:raise ArithmeticError('Known ideal point incorrectly declared impossible')
            if size==64 and method=='v1_all' and proof is not None:
                certificate=dict(row=row,token=token,session=session,order=order.tolist(),**proof)
    return records,certificate


def main():
    p=argparse.ArgumentParser();p.add_argument('--menus',type=Path,default=Path('manifests/score-clean-4096-512'));p.add_argument('--labels',type=Path,default=Path('results/clean-labels'));p.add_argument('--scenes',type=int,default=1024);p.add_argument('--workers',type=int,default=12);p.add_argument('--seed',type=int,default=270481);p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    menus=np.load(a.menus/'TRAIN.npz');bank=np.load(a.menus/'BANK.npz')['poses'];meta=json.loads((a.labels/'complete.json').read_text());scores=[]
    for v,k in [('v1','score'),('v2','score_no_ec')]:
        i=meta['cohorts'][v+'-TRAIN']['metric_names'].index(k);scores.append(np.load(a.labels/(v+'-TRAIN.npy'),mmap_mode='r')[:,:,i])
    tok,ids,gt,session,pair=(menus[name] for name in ['tokens','candidate_ids','gt','sessions','pair_id']);rng=np.random.default_rng(a.seed)
    # Sample entire matched pairs, preserving both endpoints and reporting recording identity.
    picked=rng.choice(np.unique(pair),min(len(np.unique(pair)),max(1,a.scenes//2)),replace=False);rows=np.flatnonzero(np.isin(pair,picked))
    jobs=[(int(i),str(tok[i]),int(pair[i]),str(session[i]),bank[ids[i]],gt[i],scores[0][i],scores[1][i],a.seed+int(i)) for i in rows]
    if a.workers==1:out=list(map(analyze,jobs))
    else:
        with ProcessPoolExecutor(a.workers) as ex:out=list(ex.map(analyze,jobs,chunksize=2))
    all_rows=[r for records,_ in out for r in records];proofs=[p for _,p in out if p is not None]
    with (a.output/'per-scene.jsonl').open('w') as fh:
        for row in all_rows:fh.write(json.dumps(row,separators=(',',':'))+'\n')
    with (a.output/'certificates.jsonl').open('w') as fh:
        for row in proofs:fh.write(json.dumps(row,separators=(',',':'))+'\n')
    summary={}
    for key in sorted({(x['size'],x['method']) for x in all_rows}):
        sub=[r for r in all_rows if (r['size'],r['method'])==key];active=[r for r in sub if r['edges']>0];vals=np.array([r['dual_lower'] for r in sub]);summary[f'{key[1]}_K{key[0]}']=dict(scenes=len(sub),has_comparisons=len(active),mean_edges=float(np.mean([r['edges'] for r in sub])),certified_count=int((vals>1.e-5).sum()),certified_fraction=float((vals>1.e-5).mean()),strictly_feasible_count=int((vals< -1.e-5).sum()),near_tie_count=int(((np.abs(vals)<=1.e-5)).sum()),lower_bound_quantiles=np.quantile(vals,[.25,.5,.75,.9,.99]).tolist())
    result=dict(split='TRAIN',scenes=len(rows),sessions=len(set(session[rows])),pairs=len(picked),selection_seed=a.seed,threshold=.15,speed_ceiling_mps=38.,solver='scipy HiGHS LP '+scipy_version,summary=summary,certificates_sha256=hashlib.sha256((a.output/'certificates.jsonl').read_bytes()).hexdigest());(a.output/'summary.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(summary['v1_all_K64']),flush=True)

if __name__=='__main__':main()

"""Independently replay continuous smooth-loss bounds from original TRAIN scenes."""
import argparse
from collections import Counter, defaultdict
import gzip
import json
import os
from pathlib import Path
from time import monotonic
from uuid import uuid4

import numpy as np

from adaptive_metric_data import MENU, PROTOCOLS, box, edges, embed, load_design
from continuous_ranking_cell_data import exact_cell, nearest_closed
from features_data import TASK
from features_pack import sha

CONTRACT=TASK/'research/smooth-decision-contract.md'
PHYSICAL=TASK/'runtime/smooth-choice-physical'
WORST=TASK/'runtime/continuous-ranking-cell-full'
FINITE=TASK/'runtime/ranking_decision_full'
LOSSES=('all_edge_softplus','hard16_softplus','hard16_regression')
TOLS=(1e-5,1e-3,1e-2)
BOOT=270947
DRAWS=2000
LD=np.longdouble


def load(path):
    return json.loads(Path(path).read_bytes())


def atomic(path,value):
    p=Path(path)
    tmp=p.with_name(f'.{p.name}-{uuid4().hex}')
    try:
        with tmp.open('x') as f:
            json.dump(value,f,indent=2,allow_nan=False)
            f.write('\n')
        os.link(tmp,p)
    finally:
        tmp.unlink(missing_ok=True)


def local(path):
    root=Path(path).resolve()
    for parent in (TASK/'runtime',TASK/'records',TASK/'results'):
        if root.is_relative_to(parent) and root!=parent and root.relative_to(parent).parts[0].startswith('smooth-choice-'):
            return root
    raise ValueError('Use a smooth-choice-* task-local path')


def select_hard_indices(poses,q):
    """Exactly the float32 torch.topk used by level_objective for one original menu."""
    import torch
    from direct_actor import coordinates
    with torch.no_grad():
        p=coordinates(torch.tensor(poses,dtype=torch.float32,device='cpu')[None])
        score=torch.tensor(q,dtype=torch.float32,device='cpu')[None]
        i,j=torch.triu_indices(p.shape[1],p.shape[1],1,device='cpu')
        delta=score[:,i]-score[:,j]
        dist=(p[:,i]-p[:,j]).norm(dim=-1).clamp_min(.03)
        order=(delta.abs()/(dist+.22)).topk(min(16,len(i)),dim=1).indices[0]
        return torch.stack((i[order],j[order]),1).numpy().tolist()


def sigmoid(t):
    return np.exp(-np.logaddexp(LD(0),-t))


def obj_upper(f):
    return f+LD('1e-9')*(1+abs(f))


class Objective:
    """Evaluate the declared convex function and gradient in independent precision."""
    def __init__(self,points,q,kind,hard):
        self.kind=kind
        self.points=np.asarray(points,dtype=float)
        q=np.asarray(q,dtype=float)
        if kind=='all_edge_softplus':
            if hard:
                raise ValueError('All-edge objective may not supply hard indices')
            i,j,_=edges(self.points,q)
        elif kind in LOSSES:
            edgeset=np.asarray(hard,dtype=int)
            if (edgeset.ndim!=2 or edgeset.shape[1]!=2 or np.any(edgeset<0)
                    or np.any(edgeset>=len(q)) or np.any(edgeset[:,0]>=edgeset[:,1])
                    or len(set(map(tuple,edgeset)))!=len(edgeset)):
                raise ValueError('Hard proof must preserve actual original i<j edges')
            i,j=edgeset.T
        else:
            raise ValueError(kind)
        xyz=self.points.astype(LD)
        self.delta=q.astype(LD)[i]-q.astype(LD)[j]
        diff=xyz[i]-xyz[j]
        norm=np.sqrt((diff*diff).sum(1))
        if kind!='all_edge_softplus':
            norm=np.maximum(norm,LD('.03'))
        self.h=diff/norm[:,None]
        self.m=(self.h*((xyz[i]+xyz[j])*.5)).sum(1)
        self.lo,self.hi=(np.asarray(v,dtype=LD) for v in box())
        self.scale=max(np.max(abs(self.lo)),np.max(abs(self.hi)))

    def box_feasible(self,z):
        return z.shape==(32,) and np.isfinite(z).all() and np.all(z>=self.lo) and np.all(z<=self.hi)

    def fn(self,p,grad=False):
        x=np.asarray(p,dtype=LD)
        if not len(self.delta):
            return (LD(0),np.zeros(32,dtype=LD)) if grad else np.zeros(x.shape[:-1],dtype=LD)
        s=self.m-x@self.h.T
        if self.kind=='hard16_regression':
            arg=-s-LD('.75')*self.delta
            ae=abs(arg)
            val=np.where(ae<LD('.25'),2*arg**2,ae-LD('.125'))
            target=sigmoid(self.delta/LD('.15'))
            logits=-s/LD('.1125')
            val=val+LD('.25')*((1-target)*np.logaddexp(0,logits)+target*np.logaddexp(0,-logits))
            if grad:
                ds=-np.clip(arg/LD('.25'),-1,1)-LD('.25')/LD('.1125')*(sigmoid(logits)-target)
        else:
            signed=np.sign(self.delta)
            v=signed*s/LD('.25')
            val=abs(self.delta)*np.logaddexp(0,v)/np.log(LD(2))
            if grad:
                ds=self.delta/(LD('.25')*np.log(LD(2)))*sigmoid(v)
        value=val.mean(axis=-1)
        if grad:
            return value,-(ds[:,None]*self.h).mean(0)
        return value


def numerical_agreement(saved,recomputed,name):
    if isinstance(saved,bool) or not isinstance(saved,(int,float)) or not np.isfinite(saved):
        raise ValueError(f'Nonfinite or invalid asserted {name}')
    # Never use the submitted floating answer for the inference.
    if abs(LD(saved)-recomputed)>LD('3e-9')*(1+abs(recomputed)):
        raise ValueError(f'{name} was not independently reproduced: claimed {saved}, computed {recomputed}')
    return float(abs(LD(saved)-recomputed))


def dual_lower(obj,tangent,index,ids,gamma):
    rawz=np.asarray(tangent,dtype=LD)
    if not obj.box_feasible(rawz):
        raise ValueError('Tangent must be a finite point in the registered physical box')
    if (len(ids)!=len(gamma) or len(set(ids))!=len(ids)
            or any(type(y) is not int or y<0 or y>=len(obj.points) or y==index for y in ids)
            or index is None and len(ids)):
        raise ValueError('Invalid or duplicated Voronoi multiplier IDs')
    gam=np.asarray(gamma,dtype=LD)
    if gam.shape!=(len(ids),) or not np.isfinite(gam).all() or np.any(gam<0):
        raise ValueError('Voronoi multipliers must be finite nonnegative scalars')
    at,g=obj.fn(rawz,grad=True)
    tilt=g.copy()
    offset=at-g@rawz
    if ids:
        site=obj.points[index].astype(LD)
        other=obj.points[ids].astype(LD)
        h=site-other
        dist=np.sqrt((h*h).sum(1))
        active=dist>0
        norm=h[active]/dist[active,None]
        offset+=gam[active]@((norm*(site+other[active])*.5).sum(1))
        tilt-=gam[active]@norm
    support=np.where(tilt>=0,obj.lo,obj.hi)@tilt
    raw=offset+support
    guard=LD('1e-8')*(1+abs(at)+obj.scale*(1+gam.sum()+abs(g).sum()))
    return max(LD(0),raw-guard),float(raw),float(guard)


def replay_record(obj,record,index):
    if record['index']!=index or index is not None and type(record['index']) is not int:
        raise ValueError('Wrong Voronoi cell in submitted record')
    l,raw,guard=dual_lower(obj,record['tangent'],index,record['gamma_ids'],record['gamma'])
    diff_lower=numerical_agreement(record['lower'],l,'dual lower')
    z=record['primal']
    if z is None:
        if record['upper'] is not None:
            raise ValueError('An upper bound requires a submitted feasible point')
        u=None
        diff_upper=0.
        neighbors=[]
    else:
        p=np.asarray(z,dtype=float)
        if not obj.box_feasible(p) or index is not None and not exact_cell(obj.points,index,p,[1],np.zeros(32,dtype=int)):
            raise ValueError('The archived witness is outside the exact closed Voronoi cell or box')
        v=obj_upper(obj.fn(p))
        diff_upper=numerical_agreement(record['upper'],v,'primal upper')
        if l>v:
            raise ValueError('Verified lower exceeds a verified feasible upper')
        u=float(v)
        neighbors=nearest_closed(obj.points,p,[1],np.zeros(32,dtype=int))
        if not neighbors or index is not None and index not in neighbors:
            raise ValueError('No exact admissible nearest candidate in a finite menu')
    return {'lower':float(l),'upper':u,'optimality_width':u-float(l) if u is not None else None,
            'raw_cut_lower':raw,'cut_guard':guard,'support_count':len(record['gamma_ids']),
            'claim_replay_max_difference':max(diff_lower,diff_upper),'nearest_closed':neighbors}


def torch_value_check(poses,plans,q,kind,obj):
    if kind=='all_edge_softplus':
        return None
    import torch
    from level_loss import level_objective
    mode='hard_hinge' if kind=='hard16_softplus' else 'hard_regression'
    xy=torch.tensor(poses,dtype=torch.float32)
    aux=torch.tensor(plans,dtype=torch.float32)
    scores=torch.tensor(q,dtype=torch.float32)[None]
    means=[]
    for plan in aux:
        loss,_=level_objective(plan[None],xy[None],scores,mode)
        means.append(loss.item())
    known=obj.fn(embed(plans))
    return float(np.max(abs(np.asarray(means,dtype=LD)-known)))


def replay_row(job,poses,physical_poses,names,record,*,check_torch=True):
    version=record['protocol']
    kind=record['loss']
    if version not in PROTOCOLS or kind not in LOSSES or any(record[k]!=job[k] for k in ('row','token','session','pair_id')):
        raise ValueError('Source scene and submitted certificate identity differs')
    q=job['scores'][version]
    points=job['points']
    if poses.shape!=(64,8,3) or not np.array_equal(embed(poses),points):
        raise ValueError('Original 64 ordered poses and common phi disagree')
    hard=record['hard_edges']
    expected=[] if kind=='all_edge_softplus' else select_hard_indices(poses,q)
    if hard!=expected:
        raise ValueError('Archived hard edges differ from actual ordered CPU torch.topk')
    obj=Objective(points,q,kind,hard)
    high=np.flatnonzero(q>=q.max()-.05).tolist()
    g=replay_record(obj,record['global'],None)
    if g['upper'] is None:
        raise ValueError('Unconstrained box optimum requires a feasible upper bound')
    supplied={}
    for r in record['high_cells']:
        j=r['index']
        if type(j) is not int or j not in high or j in supplied:
            raise ValueError('A high cell is unknown, below the native reward band or duplicated')
        supplied[j]=replay_record(obj,r,j)
    complete=len(supplied)==len(high)
    cells_lower=min([max(x['lower'],g['lower']) for x in supplied.values()]
                    +([] if complete else [g['lower']]))
    if cells_lower<g['lower']:
        raise ValueError('A high cell cannot improve the unconditional optimum lower')
    ups=[v['upper'] for v in supplied.values() if v['upper'] is not None]
    if set(g['nearest_closed'])&set(high):
        ups.append(g['upper'])
    class_upper=min(ups,default=None)
    continuous_lower=max(0.,cells_lower-g['upper'])
    continuous_upper=max(0.,class_upper-g['lower']) if class_upper is not None else None
    if continuous_upper is not None and continuous_lower>continuous_upper+3e-10:
        raise ValueError('Inconsistent independently computed high-loss gap interval')
    phi=embed(physical_poses)
    v=obj.fn(phi)
    ix=record['physical_index']
    if type(ix) is not int or not 0<=ix<len(v):
        raise ValueError('Invalid physical witness slot')
    best=int(np.argmin(v))
    if v[ix]-v[best]>LD('3e-9')*(1+abs(v[best])):
        raise ValueError('Published physical upper is not the best registered physical witness')
    pu=obj_upper(v[ix])
    phy_delta=numerical_agreement(record['physical_upper'],pu,'physical upper')
    inside=np.all((phi>=obj.lo)&(phi<=obj.hi),axis=1)
    fact=record.get('bounds_info',{}).get('all_physical_in_box')
    if fact is not None and fact!=bool(inside.all()):
        raise ValueError('Submitted physical membership in the box is wrong')
    boxed_best=min([obj_upper(x) for x in v[inside]],default=None)
    f_vals=obj.fn(points)
    minfinite=float(f_vals.min())
    fin_gap=float(f_vals[high].min()-f_vals.min())
    fixed_in=np.all((points>=obj.lo)&(points<=obj.hi),axis=1)
    near_winners=[j for j,x in supplied.items() if x['upper'] is not None and x['upper']-g['lower']<=TOLS[0]]
    statuses={}
    phy_gap_all=cells_lower-float(pu)
    for tol in TOLS:
        cmark='excluded' if complete and continuous_lower>tol else 'compatible' if continuous_upper is not None and continuous_upper<=tol else 'unresolved'
        phmark='excluded' if complete and boxed_best is not None and cells_lower-float(boxed_best)>tol else 'unresolved'
        statuses[str(tol)]={'continuous':cmark,'physical_inside_box':phmark,
                            'physical_any_upper_output_must_be_inside_box':'excluded' if complete and phy_gap_all>tol else 'unresolved',
                            'finite64':'excluded' if fin_gap>tol else 'compatible'}
    return {'row':job['row'],'token':job['token'],'session':job['session'],'pair_id':job['pair_id'],
            'protocol':version,'loss':kind,'hard_edges':hard,'high_slots':high,
            'high_cells_covered':sorted(supplied),'missing_high_cells':sorted(set(high)-supplied.keys()),
            'all_high_cells_verified':complete,'global':g,'cells':{str(j):k for j,k in supplied.items()},
            'high_loss_lower':cells_lower,'high_loss_upper':class_upper,
            'continuous_gap_lower':continuous_lower,'continuous_gap_upper':continuous_upper,
            'same_point_ties_high_and_low':bool(set(g['nearest_closed'])&set(high) and set(g['nearest_closed'])-set(high)),
            'high_cell_compatibility_witnesses':near_winners,
            'physical_upper':float(pu),'physical_exclusion_gap_lower_using_any_head_inside_output_only':phy_gap_all,'physical_index':ix,'physical_witness_name':str(names[ix]),
            'physical_in_box_count':int(inside.sum()),'physical_out_of_box_slots':np.flatnonzero(~inside).tolist(),
            'best_physical_in_box_upper':float(boxed_best) if boxed_best is not None else None,
            'physical_exclusion_gap_lower_inside_box':cells_lower-float(boxed_best) if boxed_best is not None else None,
            'finite64_min':minfinite,'finite64_gap':fin_gap,'finite64_out_of_box':int((~fixed_in).sum()),
            'finite64_best_ids':[int(i) for i in np.flatnonzero(f_vals<=f_vals.min()+LD('1e-12'))],
            'float32_torch_objective_max_difference':torch_value_check(poses, np.stack((poses[0],physical_poses[ix])),q,kind,obj) if check_torch else None,
            'max_claim_replay_difference':max(g['claim_replay_max_difference'],phy_delta,*[x['claim_replay_max_difference'] for x in supplied.values()]),
            'old_fixed_certified':bool(job['old'][version,64][2]),'statuses':statuses}


def rows_for(jobs,count,shard,shards):
    """The identical identity-only paired allocation used in the registered prior study."""
    g=defaultdict(list)
    for job in jobs:
        g[job['pair_id']].append(job['session'])
    pair=np.asarray(sorted(g))
    if any(len(v)!=2 for v in g.values()) or not 0<=shard<shards:
        raise ValueError('Paired scene membership, worker shard or denominator changed')
    if count==4:
        selected=pair[[0,-1]]
    elif count==2048:
        selected=pair
    elif count==256:
        sessions=sorted({s for v in g.values() for s in v})
        lookup={s:j for j,s in enumerate(sessions)}
        cells=np.asarray([[lookup[s] for s in g[p]] for p in pair])
        totals=np.bincount(cells.ravel(),minlength=len(sessions))
        observed=np.zeros(len(sessions))
        chosen=np.zeros(len(pair),dtype=bool)
        permutation=np.random.default_rng(270846).permutation(len(pair))
        for _ in range(128):
            deficit=(totals*128/len(pair)-observed)/np.sqrt(totals)
            benefit=deficit[cells].sum(1)+2*(observed[cells]==0).sum(1)
            benefit[chosen]=-np.inf
            i=permutation[np.argmax(benefit[permutation])]
            chosen[i]=True
            np.add.at(observed,cells[i],1)
        selected=pair[chosen]
    else:
        raise ValueError('Expected 4, 256 or 2048 predeclared TRAIN scenes')
    selection=set(np.array_split(selected,shards)[shard])
    rows=sorted(j['row'] for j in jobs if j['pair_id'] in selection)
    if len(rows)!=2*len(selection) or not rows:
        raise ValueError('Empty shard or broken intact pair')
    return rows


def physical_cache(folder,jobs):
    source=local(folder)
    file=source/'witness.npz'
    rec=load(source/'complete.json')
    wsha=sha(file)
    if (set(('witness_sha256','contract_sha256','rows','status','sources'))-rec.keys()
            or rec['contract_sha256']!=sha(CONTRACT) or rec['witness_sha256']!=wsha
            or not rec['status'] or rec['status'].lower() in ('running','failed')):
        raise ValueError('Frozen physical witness roster/hash note is incomplete')
    with np.load(file,allow_pickle=False) as f:
        if set(f.files)!={'rows','tokens','poses','names'}:
            raise ValueError('The physical witness bundle must only contain the registered rows, tokens, poses and names')
        ix,tokens,poses,names=(f[k] for k in ('rows','tokens','poses','names'))
    if (ix.ndim!=1 or ix.dtype.kind not in 'iu' or poses.shape!=(len(ix),32,8,3) or poses.dtype.kind!='f'
            or tokens.shape!=ix.shape or names.shape!=(32,) or len(set(names))!=32 or len(ix)!=len(set(ix))
            or not np.isfinite(poses).all()):
        raise ValueError('Physical file must contain an exact unique 32-witness deck for every listed TRAIN row')
    expected={j['row']:j['token'] for j in jobs}
    decode=lambda s: s.decode() if isinstance(s,bytes) else str(s)
    if len(ix)==0 or any(expected.get(int(i))!=decode(token) for i,token in zip(ix,tokens,strict=True)):
        raise ValueError('A physical witness crossed the TRAIN frame or frozen identity boundary')
    if isinstance(rec['rows'],list):
        if rec['rows']!=ix.tolist():
            raise ValueError('The physical row receipt disagrees on original ordering')
    elif rec['rows']!=len(ix):
        raise ValueError('The physical receipt count does not cover its rows')
    return {int(i):v for i,v in zip(ix,poses,strict=True)},[decode(n) for n in names],wsha,sha(source/'complete.json')


def open_inputs():
    jobs,info=load_design()
    with np.load(MENU/'BANK.npz',allow_pickle=False) as f:
        bank=f['poses']
    return jobs,info,bank


def iterproof(path):
    with gzip.open(path,'rt',encoding='utf-8') as f:
        yield from map(json.loads,f)


def verify_meta(root,shard,jobs):
    stem=f'shard-{shard:03d}'
    path=root/(stem+'.jsonl.gz')
    m=load(root/(stem+'.json'))
    if (m['shard']!=shard or m['proofs_sha256']!=sha(path)
            or m['contract_sha256']!=sha(CONTRACT) or m['source_sha256']!=sha(TASK/'src/smooth_choice_solve.py')
            or m['rows']!=rows_for(jobs,m['panel_scenes'],shard,m['shards'])):
        raise ValueError('Shard receipt fails full native TRAIN identity or proof file digest')
    return path,m,sha(root/(stem+'.json'))


def verify(args):
    import torch
    torch.set_num_threads(1)
    root=local(args.root); start=monotonic()
    jobs,design,bank=open_inputs()
    path,meta,mh=verify_meta(root,args.shard,jobs)
    phys,names,ps,pr=physical_cache(args.physical,jobs)
    if ps!=meta['physical_sha256'] or not set(meta['rows']).issubset(phys):
        raise ValueError('A required physical witness row is absent from the bound file')
    todo={(r,v,k) for r in meta['rows'] for v in PROTOCOLS for k in LOSSES}
    job={r['row']:r for r in jobs}
    results=[]
    for row in iterproof(path):
        key=(row['row'],row['protocol'],row['loss'])
        if key not in todo:
            raise ValueError(f'Unexpected or duplicate scene/protocol/loss proof {key}')
        source=job[key[0]]
        r=replay_row(source,bank[source['ids']],phys[key[0]],names,row)
        todo.remove(key)
        results.append(r)
    if todo:
        raise ValueError(f'Missing {len(todo)} raw objective certificates')
    results.sort(key=lambda r:(r['row'],r['protocol'],r['loss']))
    p=root/f'shard-{args.shard:03d}-verified.jsonl.gz'
    receipt=root/f'shard-{args.shard:03d}-verified.json'
    if p.exists() or receipt.exists():
        raise FileExistsError(p)
    tmp=p.with_name(f'.{p.name}-{uuid4().hex}')
    try:
        with gzip.open(tmp,'xt',compresslevel=4) as file:
            for row in results:
                file.write(json.dumps(row,allow_nan=False,separators=(',',':'))+'\n')
        os.link(tmp,p)
    finally:
        tmp.unlink(missing_ok=True)
    atomic(receipt,{'status':'PASS_INDEPENDENT_SMOOTH_PROOF_AUDIT','optimizer_calls':0,
          'proof_count':len(results),'panel_scenes':meta['panel_scenes'],'metadata_sha256':mh,
          'physical_witness_sha256':ps,'physical_receipt_sha256':pr,'verified_sha256':sha(p),
          'raw_proof_sha256':meta['proofs_sha256'],'source_sha256':sha(Path(__file__)),
          'scene_design':design['sources_sha256'],'max_claim_replay_difference':max(x['max_claim_replay_difference'] for x in results),
          'max_torch_value_difference':max(x['float32_torch_objective_max_difference'] or 0 for x in results),
          'wall_s':monotonic()-start})
    print(f'{len(results)} objective rows independently replayed with no optimization at {receipt}',flush=True)


def previous_results(wanted):
    f=load(FINITE/'summary.json'); fv=load(FINITE/'verified.json')
    fp=FINITE/'per-scene.jsonl'
    if (fv['status']!='PASS_ALL_FINITE_COMMAND_CERTIFICATES_REPLAYED'
            or fv['source_summary_sha256']!=sha(FINITE/'summary.json')
            or f['per_scene_sha256']!=sha(fp)):
        raise ValueError('Registered prior finite audit does not match its contents')
    w=load(WORST/'summary.json')
    if w['status']!='FULL_CONTINUOUS_RANKING_CELL_AUDIT_PASS':
        raise ValueError('Prior fixed worst-violation result is unavailable')
    finite={}
    alias={'all_edge_softplus':'all_edge_softplus','hard16_softplus':'hard_hinge','hard16_regression':'hard_regression'}
    with fp.open() as stream:
        for line in stream:
            row=json.loads(line)
            key=(row['row'],row['version'])
            if row['mode']=='fixed' and key in wanted:
                finite[key]={kind:row['finite_surrogate_oracles'][ref] for kind,ref in alias.items()}
    worst={}
    for filename,digest in w['receipt_sha256_by_shard'].items():
        path=WORST/filename; r=load(path)
        if sha(path)!=digest or r['status']!='INDEPENDENT_CONTINUOUS_CERTIFICATE_REPLAY_PASS':
            raise ValueError('Prior continuous verification receipt changed')
        table=path.with_suffix('.jsonl.gz')
        if sha(table)!=r['verified_rows_sha256']:
            raise ValueError('Prior continuous verified cells changed')
        for row in iterproof(table):
            key=(row['row'],row['protocol'])
            if row['mode']=='fixed' and key in wanted:
                worst[key]=row['classes']['high']
    if finite.keys()!=wanted or worst.keys()!=wanted:
        raise ValueError('Legacy comparisons must use the exact same native scenes')
    return finite,worst,{'finite_summary_sha256':sha(FINITE/'summary.json'),'finite_manifest_sha256':sha(FINITE/'verified.json'),
                         'worst_summary_sha256':sha(WORST/'summary.json')}


def old_worst(row,tol):
    if row.get('certified_all_cells_empty'):
        return 'excluded'
    low,up=row.get('Fclass_minus_Fstar_lower'),row.get('Fclass_minus_Fstar_upper')
    if row['full_cell_coverage'] and low is not None and low>tol:
        return 'excluded'
    if up is not None and up<=tol:
        return 'compatible'
    return 'unresolved'


def statistics(rows,tol):
    if not rows:
        return {'scenes':0,'recordings':0,'pairs':0}
    strata=np.asarray([r['session'] for r in rows])
    names,inv,n=np.unique(strata,return_counts=True,return_inverse=True)
    picks=np.random.default_rng(BOOT).multinomial(len(names),np.ones(len(names))/len(names),size=DRAWS)
    den=picks@n
    def proportion(flag):
        a=np.asarray(flag,dtype=float)
        sums=np.bincount(inv,weights=a,minlength=len(names))
        ci=np.quantile((picks@sums)/den,[.025,.975])
        return {'n':int(a.sum()),'fraction':float(a.mean()),'recording_bootstrap95':ci.tolist()}
    fields=('continuous','physical_inside_box','physical_any_upper_output_must_be_inside_box','finite64','worst_violation')
    groups=[{k:r['statuses'][str(tol)][k] for k in fields} for r in rows]
    reports={kind:{mark:proportion([d[kind]==mark for d in groups]) for mark in ('excluded','compatible','unresolved')}
             for kind in fields}
    transition={}
    for before in ('finite64','worst_violation'):
        combo=[f'{r[before]}->{r["continuous"]}' for r in groups]
        flags=sorted(set(combo))
        transition[before]={k:proportion([a==k for a in combo]) for k in flags}
    old_transition=Counter(f'{r["prior_finite_torch_exact_high"]}->{d["continuous"]}' for r,d in zip(rows,groups,strict=True))
    return {'scenes':len(rows),'recordings':len(names),'pairs':len({r['pair_id'] for r in rows}),
            'complete_pairs':sum(x==2 for x in Counter(r['pair_id'] for r in rows).values()),
            'estimands':reports,'paired_to_continuous':transition,'legacy_finite_exact_to_continuous':dict(old_transition),
            'recording_counts':{str(name):{'scenes':int(n[j]),'verified_continuous_exclusions':
                 int(sum(inv[k]==j and d['continuous']=='excluded' for k,d in enumerate(groups))),
                 'verified_physical_inside_exclusions':
                 int(sum(inv[k]==j and d['physical_inside_box']=='excluded' for k,d in enumerate(groups)))}
                 for j,name in enumerate(names)},
            'high_cell_complete':sum(r['all_high_cells_verified'] for r in rows),
            'global_actual_high_low_ties':sum(r['same_point_ties_high_and_low'] for r in rows),
            'physical_out_of_box_scenes':sum(r['physical_in_box_count']<32 for r in rows)}


def aggregate(args):
    root=local(args.root); jobs,design,_=open_inputs(); out=[]
    m=load(root/'shard-000.json')
    if m['panel_scenes']!=args.panel_scenes:
        raise ValueError('Wrong registered aggregate cohort size')
    wanted=set()
    proofs={}
    for i in range(m['shards']):
        n=f'shard-{i:03d}'
        path,meta,digest=verify_meta(root,i,jobs)
        result=root/(n+'-verified.jsonl.gz'); marker=root/(n+'-verified.json')
        v=load(marker)
        if (v['status']!='PASS_INDEPENDENT_SMOOTH_PROOF_AUDIT' or v['optimizer_calls']!=0
                or v['verified_sha256']!=sha(result) or v['source_sha256']!=sha(Path(__file__))
                or v['metadata_sha256']!=digest or v['raw_proof_sha256']!=sha(path)
                or v['scene_design']!=design['sources_sha256']
                or any(meta[k]!=m[k] for k in ('shards','panel_scenes','contract_sha256','physical_sha256','source_sha256'))):
            raise ValueError('A whole independent shard is missing or mismatched')
        proofs[marker.name]=sha(marker)
        for r in iterproof(result):
            out.append(r);wanted.add((r['row'],r['protocol']))
    if len(out)!=args.panel_scenes*len(PROTOCOLS)*len(LOSSES) or len({(r['row'],r['protocol'],r['loss']) for r in out})!=len(out):
        raise ValueError('Aggregation lost the original scene/metric/loss coverage')
    finite,worst,previous=previous_results(wanted)
    maxdiff=0.
    for r in out:
        key=(r['row'],r['protocol'])
        classic=finite[key][r['loss']]
        r['prior_finite_torch_exact_high']='excluded' if classic['all_exact_outside_high'] else 'compatible'
        r['prior_finite_torch_minimum']=classic['minimum']
        maxdiff=max(maxdiff,abs(r['finite64_min']-classic['minimum']))
        for tol in TOLS:
            r['statuses'][str(tol)]['worst_violation']=old_worst(worst[key],tol)
    res={}
    for p in PROTOCOLS:
        res[p]={}
        for loss in LOSSES:
            panel=[r for r in out if r['protocol']==p and r['loss']==loss]
            res[p][loss]={str(tol):{subset:statistics([r for r in panel if guard(r)],tol) for subset,guard in
                (('all',lambda r:True),('previous_fixed_certificate',lambda r:r['old_fixed_certified']),
                 ('previous_no_fixed_certificate',lambda r:not r['old_fixed_certified']))} for tol in TOLS}
    atomic(root/'summary-verified.json',{'status':'SMOOTH_TRAJECTORY_BOUND_AUDIT_COMPLETE','population':'TRAIN',
         'scope':'nearest original command under a smooth preference loss in the original box',
         'optimizer_calls':0,'scenes':args.panel_scenes,'proofs':len(out),'contract_sha256':sha(CONTRACT),
         'physical_sha256':m['physical_sha256'],'shard_verification_sha256':proofs,
         'paired_prior_artifacts':previous,'prior_finite_objective_min_max_abs_diff':maxdiff,
         'tolerances':TOLS,'recording_bootstrap_draws':DRAWS,'recording_bootstrap_seed':BOOT,
         'max_torch_objective_value_difference':max(r['float32_torch_objective_max_difference'] or 0 for r in out),
         'max_claim_replay_absolute_error':max(r['max_claim_replay_difference'] for r in out),'protocols':res})
    print(f'{args.panel_scenes} original TRAIN scenes independently verified in {root}',flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='mode',required=True)
    v=sub.add_parser('verify')
    v.add_argument('--root',type=Path,required=True)
    v.add_argument('--shard',type=int,required=True)
    v.add_argument('--physical',type=Path,default=PHYSICAL)
    a=sub.add_parser('aggregate')
    a.add_argument('--root',type=Path,required=True)
    a.add_argument('--panel-scenes',type=int,required=True,choices=(4,256,2048))
    args=p.parse_args()
    (verify if args.mode=='verify' else aggregate)(args)


if __name__=='__main__':
    main()

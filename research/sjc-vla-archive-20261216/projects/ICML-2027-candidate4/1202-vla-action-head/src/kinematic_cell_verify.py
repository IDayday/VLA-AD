"""Independently reconstruct physical inequalities and replay signed lower bounds."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from adaptive_metric_data import box, load_design
from features_data import TASK
from features_pack import sha
from smooth_choice_physical import load_corpus
from smooth_choice_verify import Objective


LD = np.longdouble
ROOT = TASK/'runtime/kinematic-cell'
PRIOR = TASK/'runtime/smooth-choice-full2048'
CONTRACT = TASK/'research/kinematic-cell-contract.md'
LOCK = TASK/'records/kinematic-cell-lock.json'
KIND = 'hard16_regression'
VEL = tuple((LD(x)/5,LD(y)/5) for x,y in ((5,0),(-5,0),(0,5),(0,-5),
    (3,4),(3,-4),(-3,4),(-3,-4),(4,3),(4,-3),(-4,3),(-4,-3)))


def read(path):
    return json.loads(path.read_bytes())


def stream(path):
    with gzip.open(path,'rt') as f:
        yield from (json.loads(line) for line in f)


def expanded_box():
    lo,hi = [a.copy() for a in box()]
    for _ in range(8):
        lo=np.nextafter(lo,-np.inf)
        hi=np.nextafter(hi,np.inf)
    return lo.astype(LD),hi.astype(LD)


def physical_system(initial):
    # Homogeneous affine forms in the original 32 coordinates, constant in entry 32.
    unit = np.eye(33,dtype=LD)
    constant = unit[32]
    sqrt8 = np.sqrt(LD(8))
    origin = constant*0
    previous_x,previous_y = origin,origin
    previous_cos,previous_sin = constant,origin
    v = LD(min(35,max(0,initial)))
    v_lo,v_hi = v,v
    heading_so_far = LD(0)
    sides = []
    for t in range(1,9):
        k=4*(t-1)
        x,y = unit[k]*5*sqrt8,unit[k+1]*2*sqrt8
        sin = unit[k+2]*sqrt8/LD('1.5')
        cos = constant+unit[k+3]*sqrt8/LD('1.5')
        dx,dy = x-previous_x,y-previous_y
        cur_low,cur_high = max(LD(0),v-3*t),min(LD(38),v+3*t)
        lower,upper=(v_lo+cur_low)/4,(v_hi+cur_high)/4
        turn=min(LD('.8'),LD('.44')*upper)
        mid=heading_so_far+turn/2
        center,radius=(lower+upper)/2,(upper-lower)/2
        for a,b in VEL:
            sides.append(a*dx+b*dy-upper*constant)
        for a,b in VEL:
            sides.append(a*cos+b*sin-constant)
        for a,b in VEL:
            sides.append(a*(cos-previous_cos)+b*(sin-previous_sin)-turn*constant)
        sides += [dy-upper*min(LD(1),mid)*constant,-dy-upper*min(LD(1),mid)*constant]
        forward=1-mid**2/2
        if forward>0:
            sides.append(-dx+lower*forward*constant)
        for a,b in VEL:
            sides.append(a*(dx-center*cos)+b*(dy-center*sin)-(radius+center*turn/2)*constant)
        previous_x,previous_y,previous_cos,previous_sin=x,y,cos,sin
        heading_so_far+=turn
        v_lo,v_hi=cur_low,cur_high
    forms=np.stack(sides)
    a=forms[:,:32];b=-forms[:,32]
    scale=max(np.max(abs(t)) for t in box())
    b += LD(2)**-36*(1+abs(b)+LD(scale)*abs(a).sum(axis=1))
    return a,b


def multipliers(ids, values, n, excluded=None):
    if (len(ids)!=len(values) or len(set(ids))!=len(ids) or
            any(type(i) is not int or i not in range(n) or i==excluded for i in ids)):
        raise ValueError('Unbound sparse multiplier index')
    v=np.asarray(values,dtype=LD)
    if v.shape!=(len(ids),) or not np.isfinite(v).all() or np.any(v<0):
        raise ValueError('Invalid nonnegative dual witness')
    return v


def verified_bound(obj, index, proof, phys, prior=False):
    mode=proof.get('type','tangent')
    is_empty=mode=='empty'
    cell_ids=proof['gamma_ids']
    weight=multipliers(cell_ids,proof['gamma'],len(obj.points),index)
    phys_ids=proof.get('physical_ids',[])
    physical=multipliers(phys_ids,proof.get('physical',[]),len(phys[1]))
    if prior and phys_ids:
        raise ValueError('A wide-box comparison used tighter physics')
    low,high=expanded_box()
    if is_empty:
        if proof['tangent'] is not None:
            raise ValueError('Empty-cell witness must be independent of the objective')
        f=LD(0);g=np.zeros(32,dtype=LD);constant=LD(0)
    else:
        point=np.asarray(proof['tangent'],dtype=LD)
        if point.shape!=(32,) or not np.isfinite(point).all():
            raise ValueError('Invalid point for the smooth first-order lower bound')
        f,g=obj.fn(point,grad=True)
        constant=f-np.dot(g,point)
    tilt=g.copy(); scale=LD(max(np.max(abs(x)) for x in box()))
    cost=LD(0)
    if cell_ids:
        x=obj.points[index].astype(LD);r=obj.points[cell_ids].astype(LD)
        differences=x-r
        lengths=np.sqrt(np.sum(differences**2,axis=1))
        nonzero=lengths>0
        h=differences[nonzero]/lengths[nonzero,None]
        b=(h*(x+r[nonzero])).sum(axis=1)/2
        w=weight[nonzero]
        tilt-=w@h;constant+=w@b
        cost+=w@(1+abs(b)+scale*abs(h).sum(axis=1))
    if phys_ids:
        a=phys[0][phys_ids];b=phys[1][phys_ids]
        tilt+=physical@a;constant-=physical@b
        cost+=physical@(1+abs(b)+scale*abs(a).sum(axis=1))
    raw=constant+np.minimum(tilt*low,tilt*high).sum()
    if prior:
        margin=LD('1e-8')*(1+abs(f)+scale*(1+weight.sum()+abs(g).sum()))
    else:
        margin=LD('1e-8')*(1+abs(f)+scale*(1+abs(g).sum())+cost)
    bound=raw-margin
    if not is_empty:
        bound=max(LD(0),bound)
    return bound


def selected(panel,group,groups):
    jobs,design=load_design()
    pairs=sorted({j['pair_id'] for j in jobs})
    if len(pairs)!=1024:
        raise ValueError('Incorrect TRAIN pairs')
    if panel==4:
        pairs=[pairs[0],pairs[-1]]
    elif panel==512:
        pairs=pairs[::4]
    valid=set(pairs[group::groups])
    return [j for j in jobs if j['pair_id'] in valid],design


def old_proofs(wanted):
    summary=read(PRIOR/'summary-verified.json')
    old={}
    for marker,digest in summary['shard_verification_sha256'].items():
        file=PRIOR/marker
        if sha(file)!=digest:
            raise ValueError('Independent prior verifier receipt changed')
        checked=read(file)
        meta=file.with_name(marker.replace('-verified',''))
        raw=meta.with_suffix('.jsonl.gz')
        if sha(meta)!=checked['metadata_sha256'] or sha(raw)!=read(meta)['proofs_sha256']:
            raise ValueError('Original tangents or multipliers changed')
        if not wanted.intersection(read(meta)['rows']):
            continue
        for row in stream(raw):
            if row['row'] in wanted and row['loss']==KIND:
                key=row['row'],row['protocol']
                if key in old:
                    raise ValueError('Repeated original smooth certificate')
                old[key]=row
    if len(old)!=2*len(wanted):
        raise ValueError('Original hard-regression loss certificates are incomplete')
    return old


def verify(panel,group,groups):
    lock=read(LOCK)
    if lock['sha256']!=sha(CONTRACT) or lock['prior_sha256']!=sha(TASK/'runtime/executable-witness/panel-2048/summary-verified.json'):
        raise ValueError('Changed kinematic comparison contract')
    folder=ROOT/'lower'/f'panel-{panel}'/f'group-{group:02d}'
    manifest=read(folder/'solve.json');source=folder/'proofs.jsonl.gz'
    if (manifest['proofs_sha256']!=sha(source) or manifest['contract_sha256']!=lock['sha256'] or
            (manifest['panel'],manifest['group'],manifest['groups'])!=(panel,group,groups)):
        raise ValueError('Source proof bundle does not match the registered panel')
    jobs,_=selected(panel,group,groups)
    by_row={j['row']:j for j in jobs}
    corpus,positions,_,_=load_corpus(jobs)
    initial={j['row']:float(corpus['aux'][ix,16]) for j,ix in zip(jobs,positions,strict=True)}
    prior=old_proofs(set(by_row))
    seen={};max_error=0.
    for data in stream(source):
        k,v=data['row'],data['protocol'];job=by_row[k];old=prior[k,v]
        if (k,v) in seen or (data['pair_id'],data['token'],data['session'])!=(job['pair_id'],job['token'],job['session']):
            raise ValueError('Changed original scene')
        if data['hard_edges']!=old['hard_edges'] or abs(data['initial_speed_mps']-np.clip(initial[k],0,35))>1e-7:
            raise ValueError('Loss edge or physical initial speed identity changed')
        obj=Objective(job['points'],job['scores'][v],KIND,old['hard_edges'])
        phys=physical_system(initial[k])
        cellmap={e['index']:e for e in data['cells']}
        high=np.flatnonzero(job['scores'][v]>=job['scores'][v].max()-.05).tolist()
        if len(cellmap)!=len(data['cells']) or set(cellmap)!=set(high):
            raise ValueError('All near-best sites, including ties, must be represented')
        older={e['index']:e for e in old['high_cells']}
        wide=[];tight=[];keeping_empty=[];empty=0
        for site in high:
            proof=cellmap[site];oldrow=older.get(site,old['global'])
            ref=verified_bound(obj,site,oldrow,phys,prior=True)
            wide.append(float(np.nextafter(float(ref),-np.inf)))
            mode=proof['type']
            if mode=='prior':
                if (proof['tangent']!=oldrow['tangent'] or proof['gamma_ids']!=oldrow['gamma_ids'] or
                        proof['gamma']!=oldrow['gamma'] or proof.get('physical_ids',[])):
                    raise ValueError('Unchanged prior certificate has a different tangent or multiplier')
                bound=ref
            elif mode in ('tangent','empty'):
                bound=verified_bound(obj,site,proof,phys)
            else:
                raise ValueError('Unknown lower-bound witness type')
            submitted=float(proof['lower'])
            if not np.isfinite(submitted) or abs(submitted-float(bound))>5e-8*(1+abs(submitted)):
                raise ValueError(f'Independent replay differs at {k}/{v}/{site}: {submitted} vs {bound}')
            err=abs(submitted-float(bound));max_error=max(max_error,err)
            lower=min(submitted,float(np.nextafter(float(bound),-np.inf)))
            if mode=='empty':
                if lower<=0:
                    raise ValueError('Claimed empty high cell has no positive separating witness')
                empty+=1
                keeping_empty.append(wide[-1])
            else:
                tight.append(max(wide[-1],lower))
                keeping_empty.append(tight[-1])
        seen[k,v]={'row':k,'protocol':v,'token':job['token'],'session':job['session'],'pair_id':job['pair_id'],
                   'initial_speed_mps':initial[k],'wide_lower':min(wide),'tight_lower':min(tight) if tight else None,
                   'tight_with_prior_for_empty_cells':min(keeping_empty),'empty_high_cells':empty,
                   'high_cells':len(high),'all_high_cells_empty':not tight}
    if set(seen)!=set(prior):
        raise ValueError('Missing guarded high-cell comparisons')
    out=folder/'independent.json'
    out.write_text(json.dumps({'status':'LOWER_BOUNDS_INDEPENDENTLY_REPLAYED','rows':list(seen.values()),
        'scene_protocols':len(seen),'max_abs_difference':max_error,'verifier_sha256':sha(Path(__file__)),
        'solve_sha256':sha(folder/'solve.json'),'contract_sha256':sha(CONTRACT)},allow_nan=False)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--panel',type=int,choices=(4,512,2048),required=True)
    p.add_argument('--group',type=int,default=0)
    p.add_argument('--groups',type=int,default=1)
    a=p.parse_args()
    verify(a.panel,a.group,a.groups)

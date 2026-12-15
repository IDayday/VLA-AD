"""Independently replay all finite ranking-decision LP certificates without solving again."""
import argparse
from collections import Counter
from pathlib import Path
from time import monotonic

import numpy as np

from adaptive_metric_data import edges, load_design
from features_data import TASK
from features_pack import sha
from ranking_decision_cost import (HIGH_BAND, LOSSES, MODES, NATIVE, NEAR, PREVIOUS, PROOF_TOL,
                                   REWARD_EPS, ROUNDING_GUARD, local, read, write)


def verify_support_budget(cost,groups,lo,hi):
    typ=np.longdouble
    n=np.bincount(groups).astype(typ)
    c=np.asarray([cost[groups==i].sum() for i in range(len(n))],dtype=typ)
    idx=np.argsort(c/n,kind='stable'); steps=(hi-lo)*n[idx]
    total=n.sum()*(1-lo)
    addition=np.clip(total-(np.cumsum(steps)-steps),0,steps)
    return float(lo*c.sum()+((c[idx]/n[idx])*addition).sum())


def replay_center_bounds(work,job,protocol,family,arrays,i):
    p=job['points'].astype(np.longdouble); q=job['scores'][protocol].astype(float)
    l,r,_=edges(np.asarray(p,float),q)
    group=np.arange(32) if family=='diag32' else np.tile((0,1,2,2),8) if family=='group3' else np.zeros(32,int)
    g=int(group.max()+1); lo,hi=(1.,1.) if family=='fixed' else (.25,4.)
    weights=arrays['w'][i,:,:g].astype(np.longdouble)
    counts=np.bincount(group)
    if np.any(weights<lo) or np.any(weights>hi) or np.max(np.abs(weights@counts-32))>1e-10:
        raise ValueError('Stored primal weights are outside the registered budget')
    norms=np.sqrt(((p[l]-p[r])**2).sum(1))
    displacement=(p[:,None]-p[None])**2/2
    distances=np.einsum('ijk,ik->ij',displacement,weights[:,group])
    cols=np.column_stack((l,r)); valid_pairs={tuple(pair):n for n,pair in enumerate(cols)}
    upper=np.max((distances[:,l]-distances[:,r])/norms,axis=1) if len(l) else np.zeros(len(p))
    lower=np.empty(len(p)); offsets=arrays['dual_offsets']
    for j,center in enumerate(p):
        row=i*64+j; a,b=offsets[row:row+2]
        la=arrays['dual_lambda'][a:b].astype(np.longdouble)
        win=arrays['dual_preferred'][a:b]; lose=arrays['dual_other'][a:b]
        if not len(l):
            if len(la): raise ValueError('Unexpected proof for empty preferences')
            lower[j]=0.; continue
        if (not len(la) or np.any(la<0) or not np.isfinite(la).all() or abs(la.sum()-1)>1e-10
                or len(set(zip(map(int,win),map(int,lose))))!=len(la)):
            raise ValueError('Bad or repeated material-edge dual support')
        idx=np.asarray([valid_pairs[int(x),int(y)] for x,y in zip(win,lose,strict=True)])
        # Directly recompute each weighted distance-difference coefficient from actual phi coordinates.
        dual=(la/la.sum())@((displacement[j,win]-displacement[j,lose])/norms[idx,None])
        lower[j]=verify_support_budget(dual,group,lo,hi)
    signed=np.column_stack((lower,np.asarray(upper,float))); saved=arrays['signed'][i]
    delta_signed=float(np.max(np.abs(signed-saved))); sol=arrays['lp_steps'][i,:,0]
    if np.max(np.abs(signed-sol[:,None]))>3e-6 or delta_signed>1e-9 or np.max(lower-upper)>ROUNDING_GUARD:
        raise ValueError(f'Material-edge proof does not close for {(job["row"],protocol,family)}')
    interval=np.maximum(0.,signed+[-ROUNDING_GUARD,ROUNDING_GUARD]) if len(l) else np.zeros_like(signed)
    if np.max(np.abs(interval-arrays['bounds'][i]))>1e-9:
        raise ValueError('Positive-violation intervals do not replicate')
    good=q>=q.max()-HIGH_BAND-REWARD_EPS
    opt=interval.min(0); high=interval[good].min(0)
    diff=np.maximum(0.,[high[0]-opt[1],high[1]-opt[0]])
    if (abs(diff[0]-work['gap_lower'])>1e-9 or abs(diff[1]-work['gap_upper'])>1e-9
            or bool(diff[0]>PROOF_TOL)!=work['strict_high_excluded'] or bool(diff[1]<=PROOF_TOL)!=work['high_compatible_at_tolerance']):
        raise ValueError('Incompatible published high-return decision classification')
    winner=q>=q.max()-REWARD_EPS
    for value in NEAR:
        possible=interval[:,0]<=opt[1]+value; sure=interval[:,1]<=opt[0]+value
        arg=int(np.argmin(interval[:,1])); compete=np.arange(len(q))!=arg
        if np.all(interval[compete,0]>interval[arg,1]): sure[arg]=True
        record=work['tie_and_near_opt'][str(value)]
        actual=(int((possible&good).sum()),int((sure&good).sum()),int((possible&winner).sum()),int((sure&winner).sum()))
        if actual!=tuple(record[k] for k in ('possible_high','guaranteed_high','possible_winner','guaranteed_winner')):
            raise ValueError('Published near-optimal witness counts drifted')
    return delta_signed,float(np.max(interval[:,1]-interval[:,0]))


def verify(args):
    start=monotonic(); out=local(args.root)
    meta=read(out/'summary.json')
    if meta['status']!='computed_requires_independent_release_replay' or meta['population']!='TRAIN':
        raise ValueError('Incorrect run evidence')
    for name in ('candidate-profiles.npz','per-scene.jsonl'):
        key=name.split('.')[0].replace('-','_')+'_sha256'
        if sha(out/name)!=meta[key]: raise ValueError(f'Modified estimator artifact: {name}')
    for name,expected in meta['source_sha256'].items():
        if sha(TASK/'src'/name)!=expected: raise ValueError(f'Frozen script changed: {name}')
    jobs,design=load_design(meta['smoke_pairs']); book={j['row']:j for j in jobs}
    if design!=meta['input_design']: raise ValueError('The original paired TRAIN design changed')
    for name in ('summary','verified','per_scene'):
        f={'summary':'summary.json','verified':'verified.json','per_scene':'per-scene.jsonl'}[name]
        if sha(PREVIOUS/f)!=meta['continuous_reference'][name+'_sha256']:
            raise ValueError('Continuous-box reference changed before publication')
    paired=set(meta['adaptive_pair_ids']); prereg=set(meta['registered_adaptive_pair_ids'])
    if not prereg<=paired: raise ValueError('Predeclared pairs must be nested')
    expected={(j['row'],v,m) for j in jobs for v in NATIVE for m in (MODES if j['pair_id'] in paired else MODES[:1])}
    with np.load(out/'candidate-profiles.npz',allow_pickle=False) as f:
        arrays={k:f[k] for k in f.files}
    if (tuple(arrays['loss_names'])!=LOSSES or arrays['bounds'].shape!=(len(expected),64,2)
            or len(arrays['dual_offsets'])!=len(expected)*64+1 or arrays['dual_offsets'][-1]!=len(arrays['dual_lambda'])
            or not np.isfinite(arrays['losses']).all() or not np.all(np.diff(arrays['dual_offsets'])>=0)):
        raise ValueError('Per-candidate profiles or witness archive malformed')
    seen=set(); width=error=0.; flags=Counter()
    with (out/'per-scene.jsonl').open() as handle:
        for i,line in enumerate(handle):
            from json import loads
            rec=loads(line); key=(rec['row'],rec['version'],rec['mode'])
            if key not in expected or key in seen or key!=(arrays['row'][i],arrays['version'][i],arrays['mode'][i]):
                raise ValueError('Unknown, duplicate or displaced source scene or metric')
            job=book[key[0]]
            if (any(rec[k]!=job[k] for k in ('token','pair_id','session')) or not np.array_equal(arrays['ids'][i],job['ids'])
                    or not np.array_equal(arrays['points'][i],job['points']) or not np.array_equal(arrays['reward'][i],job['scores'][key[1]])):
                raise ValueError('Certificate is not over the original token, candidate command and native score')
            a,b=replay_center_bounds(rec,job,key[1],key[2],arrays,i)
            width=max(width,b); error=max(error,a); seen.add(key)
            flags[key[1],key[2],rec['strict_high_excluded']]+=1
    if seen!=expected: raise ValueError('Missing or extra original rows')
    result={'status':'PASS_ALL_FINITE_COMMAND_CERTIFICATES_REPLAYED','source_summary_sha256':sha(out/'summary.json'),
            'profiles':len(seen)*64,'scenario_protocol_mode_rows':len(seen), 'returned_lp_called':False,
            'max_independent_signed_error':error,'max_certified_positive_interval_width':width,'elapsed_s':monotonic()-start,
            'strict_exclusion_by_protocol_family':{'/'.join([v,m,str(k)]):n for (v,m,k),n in flags.items()},
            'source_sha256':sha(Path(__file__))}
    write(out/'verified.json',result); print(result)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--root',type=Path,required=True);verify(p.parse_args())

"""Compare demonstration-space choices using native, independently verified TRAIN outcomes."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

from pack_labels import atomic_json
from tracking_geometry import activate_runtime, NativeExecution, COARSE_STEPS

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'cache/clean_bank'


def read(path):
    return json.loads(path.read_bytes())


def bounds(grid,x):
    x=np.clip(x,grid[0],grid[-1])
    hi=np.searchsorted(grid,x,side='right').clip(1,len(grid)-1)
    lo=hi-1
    return lo[:,None],hi[:,None],((x-grid[lo])/(grid[hi]-grid[lo]))[:,None,None,None]


def geometry(table,vx,ax,ids):
    i,j,z=bounds(table['speed'],vx)
    h,k,w=bounds(table['accel'],ax)
    xy=table['tracked'][...,:2]
    return ((1-z)*((1-w)*xy[i,h,ids]+w*xy[i,k,ids])+
            z*((1-w)*xy[j,h,ids]+w*xy[j,k,ids]))


def paired(diff,sessions):
    names,ids=np.unique(sessions,return_inverse=True)
    n=np.bincount(ids)
    sums=np.bincount(ids,weights=diff)
    picks=np.random.default_rng(20261202).integers(len(n),size=(4000,len(n)))
    draws=sums[picks].sum(1)/n[picks].sum(1)
    return {'points':float(100*np.mean(diff)), 'ci95_points':(100*np.quantile(draws,[.025,.975])).tolist(),
            'recordings':len(n)}


def run(args):
    corpus=ROOT/'cache/corpus-v1/TRAIN'
    all_tokens=np.load(corpus/'tokens.npy')
    inputs=np.load(corpus/'aux.npy',mmap_mode='r')
    targets=np.load(corpus/'labels.npy',mmap_mode='r')
    logs=np.load(corpus/'logs.npy')
    dirs=[DATA/(v+'-TRAIN-20k') for v in ('v1.1','v2.2')]
    tokens=np.load(dirs[0]/'token.npy')
    candidates=np.load(dirs[0]/'candidate_ids.npy')
    if not np.array_equal(tokens,np.load(dirs[1]/'token.npy')) or not np.array_equal(candidates,np.load(dirs[1]/'candidate_ids.npy')):
        raise ValueError('Native scoring conditions must match')
    with np.load(DATA/'BANK.npz') as bank:
        landmarks=set(bank['expert_token'])
    fitted=set(read(DATA/'TRAIN-4k.json')['tokens'])
    excluded=fitted|landmarks
    valid=np.array([i for i,t in enumerate(tokens) if t not in excluded])
    if len(valid)>16000 or len(valid)<15000:
        raise ValueError('Unexpected held-out TRAIN population')
    if args.smoke:
        valid=valid[:8]
    tokens=tokens[valid]
    candidates=candidates[valid].astype(np.int64)
    ix=np.searchsorted(all_tokens,tokens)
    if not np.array_equal(all_tokens[ix],tokens):raise ValueError('Missing expert or observation')
    sessions=np.array([n.rsplit('_',2)[0] for n in logs[ix]])
    aux=inputs[ix]
    gt=targets[ix]
    with np.load(ROOT/'cache/clean-execution/geometry.npz') as archive:
        table={k:archive[k] for k in archive.files}
    sources=[np.load(d/'metrics.npy',mmap_mode='r')[valid] for d in dirs]
    field_names=[read(d/'complete.json')['metrics'] for d in dirs]
    arms={name:[] for name in ('raw','executed','fixed')}
    raw_ade={name:[] for name in arms}
    physical_ade={name:[] for name in arms}
    ordered=sorted(range(len(tokens)),key=lambda i:hashlib.sha256(('demo-check/'+tokens[i]).encode()).digest())
    audit_set=set(ordered[:64])
    exact=[]
    activate_runtime('v2.2',ROOT/'cache/demo-alignment/native-runtime')
    for start in range(0,len(tokens),128):
        sl=slice(start,min(start+128,len(tokens)))
        ids=candidates[sl]
        a=aux[sl]
        raw=table['poses'][ids][...,:2]
        executed=geometry(table,a[:,16],a[:,18],ids)
        fixed=geometry(table,np.full(len(a),6.),np.zeros(len(a)),ids)
        dist={key:np.linalg.norm(tr-gt[sl,None,:,:2],axis=-1).mean(-1)
              for key,tr in [('raw',raw),('executed',executed),('fixed',fixed)]}
        for key in arms:
            pick=dist[key].argmin(1)
            arms[key].append(pick)
            physical_ade[key].append(dist['executed'][np.arange(len(ids)),pick])
            raw_ade[key].append(dist['raw'][np.arange(len(ids)),pick])
        for j in range(len(a)):
            i=start+j
            if i not in audit_set:continue
            native=NativeExecution(table['poses'][ids[j]],interval=.5)
            # The official initial simulator also receives lateral velocity and acceleration.
            tracked=native.run(float(a[j,16]),float(a[j,18]),vy=float(a[j,17]),ay=float(a[j,19]))[:,COARSE_STEPS,:2]
            costs=np.linalg.norm(tracked-gt[i,None,:,:2],axis=-1).mean(-1)
            approx=int(dist['executed'][j].argmin())
            exact.append({'token':str(tokens[i]),'matched':int(costs.argmin())==approx,
                          'extra_ADE_m':float(costs[approx]-costs.min()),
                          'position_error_p95_m':float(np.quantile(np.linalg.norm(tracked-executed[j],axis=-1),.95))})
    arms={k:np.concatenate(v) for k,v in arms.items()}
    scene=np.arange(len(tokens))
    scores={}
    per_scene={'token':tokens,'session':sessions,'vx':aux[:,16]}
    summary={}
    for k,choice in arms.items():
        per_scene[k+'_command']=candidates[scene,choice]
        row=[v[scene,choice] for v in sources]
        scores[k]=np.stack([v[:,-1] for v in row],axis=1)
        per_scene[k+'_native']=scores[k]
        summary[k]={'mean_raw_ADE_m':float(np.mean(np.concatenate(raw_ade[k]))),
                    'mean_executed_ADE_m':float(np.mean(np.concatenate(physical_ade[k]))),
                    'native_points':(100*scores[k].mean(0)).tolist(),
                    'changed_vs_raw':float(np.mean(choice!=arms['raw'])),
                    'submetrics':{v:dict(zip(names,arr.mean(0).tolist())) for v,names,arr in zip(('v1.1','v2.2'),field_names,row)}}
    tests={}
    for key,(lo,hi) in {'all':(-np.inf,np.inf),'near_stop':(-np.inf,.5),'slow':(.5,3.),'city':(3.,9.),'faster':(9.,np.inf)}.items():
        mask=(aux[:,16]>=lo)&(aux[:,16]<hi)
        if not mask.any():continue
        difference=(scores['executed']-scores['raw'])[mask]
        tests[key]={'count':int(mask.sum()),'v1':paired(difference[:,0],sessions[mask]),'v2_noEC':paired(difference[:,1],sessions[mask]),
                    'mean':paired(difference.mean(1),sessions[mask])}
    main=tests['all']
    passed=main['mean']['points']>=.2 and main['mean']['ci95_points'][0]>0 and min(main['v1']['points'],main['v2_noEC']['points'])>=0
    args.out.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(args.out/'per-scene.npz',**per_scene)
    atomic_json(args.out/'summary.json',{'status':'SMOKE' if args.smoke else 'PASS','rows':len(tokens),'recordings':len(set(sessions)),
          'rule_met':bool(passed),'future_is_privileged':True,'native_audit':exact,'arms':summary,'comparisons':tests})
    print(len(tokens),main,'future-label screen',bool(passed))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--smoke',action='store_true')
    p.add_argument('--out',type=Path,required=True)
    run(p.parse_args())

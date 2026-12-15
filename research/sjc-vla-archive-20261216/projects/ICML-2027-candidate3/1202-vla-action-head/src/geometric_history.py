"""Compare physical compatibility and geometric overlap for the same prior reconstructed by an official request."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
from pathlib import Path
import numpy as np
from credit_inertia import Tracker
from credit_inertia_agentinput import OVERLAP_STEPS,tracker_state
from pack_labels import atomic_json
from residual_panel import ROOT,read,sha
from tracking_geometry import load_vocabulary

INPUT=ROOT/'cache/agentinput-inertia-v1'
BASE=ROOT/'runs/geometric-history-v1'
REG=ROOT/'notes/geometric-history-control.md'
LOCK=ROOT/'results/geometric-history-v1/selection.json'
LAMBDAS=(0.,.001,.0025,.005,.01,.02,.04,.08,.16)
FAMILIES=('command-hausdorff','tracked-ade','ec-command-hausdorff','ec-tracked-ade')


def transform(paths,state):
    x,y,h=state[:3];c,s=np.cos(float(h)),np.sin(float(h))
    rot=np.array([[c,-s],[s,c]])
    curve=np.concatenate([np.zeros((len(paths),1,2)),paths[:,:,:2]],axis=1)
    return curve@rot.T+np.array([x,y])


def hausdorff(reference,candidates):
    square=((reference[None,:,None,:]-candidates[:,None,:,:])**2).sum(-1)
    return np.sqrt(np.maximum(square.min(1).max(1),square.min(2).max(1)))


def start():
    global TRACKER
    TRACKER=Tracker()


def measures(i):
    ids=NOW['ids'][i];old=int(OBS['previous_action_id'][i]);pose=OBS['local'][i]
    if old<0:return np.zeros(64),np.zeros(64),np.ones(64,bool)
    candidates=TRACKER.vocabulary[ids]
    previous=TRACKER.vocabulary[old:old+1]
    ahead=transform(candidates,pose[-1])[:,:-OVERLAP_STEPS]
    before=transform(previous,pose[-2])[0,OVERLAP_STEPS:]
    path=hausdorff(before,ahead)
    if FIXTURE:
        from scipy.spatial.distance import directed_hausdorff
        for j in (0,7,63):
            expected=max(directed_hausdorff(before,ahead[j])[0],directed_hausdorff(ahead[j],before)[0])
            np.testing.assert_allclose(path[j],expected,rtol=1e-12,atol=1e-12)
    current=TRACKER.run(tracker_state(pose[-1]),candidates)
    prior=TRACKER.run(tracker_state(pose[-2],prior=True),previous)
    aligned=np.linalg.norm(prior[0,OVERLAP_STEPS:,:2]-current[:,:-OVERLAP_STEPS,:2],axis=-1).mean(1)
    ec=TRACKER.comfort_matrix(prior,current,OVERLAP_STEPS)[0]
    return path,aligned,ec


def grid_name(family,lam):
    return family+'-l'+str(round(lam*10000)).zfill(4)


def main(a):
    global NOW,OBS,FIXTURE
    FIXTURE=a.scope=='TRAIN-fixture'
    src=INPUT/a.scope
    source=src/'observation/observed.npz';menu=src/'current/menu.npz'
    proof=read(source.parent/'PASS.json')
    if proof['source_sha256']!=sha(source) or proof['current_menu_sha256']!=sha(menu):
        raise ValueError('Observations and actions must come from the verified standard input')
    with np.load(menu) as z:NOW={k:z[k] for k in ('token','ids','base','chosen','indices')}
    with np.load(source) as z:OBS={k:z[k] for k in ('token','indices','local','previous_action_id')}
    for k in ('token','indices'):np.testing.assert_array_equal(NOW[k],OBS[k])
    if a.workers==1:
        start();data=list(map(measures,range(len(NOW['token']))))
    else:
        with ProcessPoolExecutor(max_workers=a.workers,initializer=start,mp_context=mp.get_context('fork')) as pool:
            data=list(pool.map(measures,range(len(NOW['token'])),chunksize=8))
    path,aligned,ec=map(np.stack,zip(*data,strict=True))
    if not np.isfinite(path).all() or not np.isfinite(aligned).all() or np.min([path.min(),aligned.min()])<0:
        raise ValueError('Invalid geometric cost')
    check=src/'strict-ec/menu-ec.npz'
    if read(check.parent/'PASS.json')['sha256']!=sha(check):
        raise ValueError('Independent physical reference changed')
    with np.load(check) as z:
        np.testing.assert_array_equal(z['token'],NOW['token']);np.testing.assert_array_equal(z['ec'],ec)
    physical=.005*np.log(.01+.99*ec)
    q=NOW['base'].astype(np.float64);ids=NOW['ids'];ix=np.arange(len(q));tokens=NOW['token']
    out=BASE/a.scope;out.mkdir(exist_ok=True,parents=True)
    if FIXTURE or a.scope=='TUNE-dev':
        policy_specs={grid_name(f,lam):(f,lam) for f in FAMILIES for lam in LAMBDAS if lam}
    else:
        frozen=read(LOCK);policy_specs={s['name']:(f,s['lambda']) for f,models in frozen['choices'].items() for s in models.values()}
    scores={'base':ids[ix,q.argmax(1)],'physical-ec':ids[ix,(q+physical).argmax(1)]}
    np.testing.assert_array_equal(scores['base'],NOW['chosen'])
    for name,(f,lam) in policy_specs.items():
        cost=aligned if f.endswith('tracked-ade') else path
        u=q-lam*np.log1p(cost)
        if f.startswith('ec-'):u+=physical
        scores[name]=ids[ix,u.argmax(1)]
    vocabulary=load_vocabulary();pol=[]
    for name,actions in scores.items():
        p=out/(name+'.npz')
        np.savez_compressed(p,token=tokens,action_id=actions,poses=vocabulary[actions])
        pol.append({'name':name,'path':str(p),'interval':.1,'sha256':sha(p)})
    atomic_json(out/'policies.json',{'policies':pol})
    np.savez_compressed(out/'costs.npz',token=tokens,command_hausdorff=path,tracked_ade=aligned,ec=ec)
    atomic_json(out/'PASS.json',{'status':'PASS','scope':a.scope,'observations':len(q),'policies':len(scores),
            'registration':sha(REG),'official_inputs':sha(source.parent/'PASS.json'),'all_ec_entries_equal':int(ec.size),
            'costs':sha(out/'costs.npz'),'policy_manifest':sha(out/'policies.json')})
    print(a.scope,len(q),len(scores),ec.size,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scope',required=True);p.add_argument('--workers',type=int,default=1);main(p.parse_args())

"""Test whether held-out action directions expose a transferable change in scene utility."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from score_pack import PackedDriveSuprim, label_proxy
from score_v1_pack import PackedDawamV1
from train_data import embedding


def safe_correlation(x,y):
    x=x-x.mean();y=y-y.mean();value=np.sqrt((x*x).sum()*(y*y).sum())
    return float(np.dot(x,y)/value) if value>1e-9 else 0.


def statistics(x,prediction,masked):
    out={'comparisons':int(masked.sum())}
    if out['comparisons']:
        y=x[masked];pred=prediction[masked]
        out.update(sign_accuracy=float(np.mean((y*pred>0)+.5*(pred==0))),
                   signed_alignment=float(np.mean(np.sign(y)*np.sign(pred))),
                   mean_absolute_target=float(np.abs(y).mean()),corr=safe_correlation(y,pred))
    return out


def run(args):
    p=np.load(args.context);keys=('token','session','aux','gt','matched','plausible');d={k:p[k] for k in keys}
    bank=PackedDriveSuprim(args.v2);v1=PackedDawamV1(args.v1)
    geometry=embedding(bank.poses_2hz)/np.sqrt(8);expert=embedding(d['gt'])/np.sqrt(8)
    rng=np.random.default_rng(args.seed);n=len(d['token']);sample=rng.choice(np.flatnonzero(d['matched'][:,0]>=0),min(n,args.pairs),replace=False)
    data=[];pair_info=[]
    for ia in sample:
        ib=d['matched'][ia,0];ids=np.intersect1d(d['plausible'][ia],d['plausible'][ib])
        if len(ids)<48:continue
        rng.shuffle(ids);mid=int(len(ids)*.6);fit=ids[:mid];test=ids[mid:]
        q=[]
        for source in (ia,ib):
            t=str(d['token'][source]);q.append(np.stack((v1.targets(t,ids)[:,-1],label_proxy(bank.targets(t,ids))),axis=-1).astype('float32'))
        q=np.stack(q);utility=q[0]-q[1]
        phi=geometry[fit];mu=phi.mean(0);X=phi-mu;Y=utility[:mid]-utility[:mid].mean(0)
        coef=np.linalg.solve(X.T@X+args.ridge*np.eye(X.shape[1]),X.T@Y)
        N=args.edges;x=rng.integers(len(test),size=N);y=(x+rng.integers(1,len(test),size=N))%len(test)
        direction=geometry[test[x]]-geometry[test[y]]
        predicted=direction@coef
        human=direction@(expert[ia]-expert[ib]);gaps=q[:,mid+x]-q[:,mid+y];cross=gaps[0]-gaps[1]
        data.append(dict(target=cross,oracle=predicted,expert=np.repeat(human[:,None],2,axis=1),reversal=(gaps.prod(0)<0)&(np.abs(gaps).min(0)>=args.margin)))
        pair_info.append([str(d['token'][ia]),str(d['token'][ib])])
    if not data:raise ValueError('Zero valid scene pairs')
    values={k:np.stack([s[k] for s in data]) for k in data[0]};args.output.mkdir(parents=True,exist_ok=False)
    np.savez_compressed(args.output/'per-pair.npz',tokens=np.array(pair_info),**values)
    summary={}
    for i,mode in enumerate(['published_v1','published_v2_components']):
        target=values['target'][...,i];reversal=values['reversal'][...,i];large=np.abs(target)>=args.margin
        output={}
        for key in ['oracle','expert']:
            pred=values[key][...,i];output[key]={name:statistics(target,pred,mask) for name,mask in [('material_cross',large),('two_sided_reversal',reversal)]}
        output['material_reversal_rate']=float(reversal.mean());summary[mode]=output
    meta=dict(num_pairs=len(data),disjoint_action_id_sets=True,observed_source='TRAIN',seed=args.seed,margin=args.margin,ridge=args.ridge,source=str(args.context),summary=summary)
    (args.output/'summary.json').write_text(json.dumps(meta,indent=2)+'\n');print(json.dumps(meta),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--context',type=Path,default=Path('results/matches/TRAIN.npz'));p.add_argument('--v1',type=Path,default=Path('results/dawam-v1-pack'));p.add_argument('--v2',type=Path,default=Path('results/drivesuprim-pack'));p.add_argument('--pairs',type=int,default=512);p.add_argument('--edges',type=int,default=128);p.add_argument('--seed',type=int,default=270425);p.add_argument('--margin',type=float,default=.15);p.add_argument('--ridge',type=float,default=.15);p.add_argument('--output',type=Path,required=True);run(p.parse_args())

"""Compare selected single-stage policies with paired recording-session uncertainty."""
import argparse
import csv
import gzip
import json
from pathlib import Path
import numpy as np


def per_scene(path):
    with gzip.open(path,'rt') as f:
        rows=list(csv.DictReader(f))
    scores={r['token']:float(r['score']) for r in rows}
    if len(scores)!=len(rows) or not np.isfinite(list(scores.values())).all():raise ValueError('Duplicate or incomplete per-scene scores')
    return scores


def clustered(diffs,session,seed=270499):
    names,g=np.unique(session,return_inverse=True);count=np.bincount(g);sums=np.bincount(g,weights=diffs);rng=np.random.default_rng(seed)
    picks=rng.integers(0,len(names),(4000,len(names)));means=sums[picks].sum(1)/count[picks].sum(1)
    return {'mean_points':float(diffs.mean()),'ci95_session_points':np.quantile(means,[.025,.975]).tolist(),'recordings':len(names),'scenes':len(g),'improved_scenes':int((diffs>1e-6).sum()),'worsened_scenes':int((diffs< -1e-6).sum())}


def main():
    p=argparse.ArgumentParser();p.add_argument('--scores',type=Path,required=True);p.add_argument('--corpus',type=Path,required=True);p.add_argument('--split',default='TUNE');p.add_argument('--treatment',default='matched');p.add_argument('--control',action='append');p.add_argument('--seeds',type=int,default=3);p.add_argument('--suffix',default='');p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    controls=args.control or ['within','distill','ridge'];root=args.corpus/args.split;mapping=dict(zip(np.load(root/'token.npy'),np.load(root/'session.npy')));all_results={}
    for proto in ('v1','v2'):
        data=json.loads((args.scores/proto/'complete.json').read_text());values=data['models'];all_results[proto]={'scores':{k:v['value'] for k,v in values.items()},'paired':{}}
        for control in controls:
            seeds=[];matrix=[];tokens=None
            for seed in range(1,args.seeds+1):
                treatment=f'{args.treatment}-s{seed}{args.suffix}';baseline=f'{control}-s{seed}{args.suffix}'
                ar,br=(per_scene(args.scores/proto/n/'per-scene.csv.gz') for n in (treatment,baseline))
                if set(ar)!=set(br) or (tokens is not None and set(ar)!=set(tokens)):raise ValueError('Unpaired scores')
                if tokens is None:tokens=sorted(ar)
                delta=100*np.array([ar[t]-br[t] for t in tokens]);matrix.append(delta)
                seeds.append(dict(seed=seed,treatment_points=values[treatment]['value'],control_points=values[baseline]['value'],paired_points=float(delta.mean())))
            out=clustered(np.mean(matrix,axis=0),np.array([mapping[t] for t in tokens]));out['seeds']=seeds;all_results[proto]['paired'][control]=out
    args.output.write_text(json.dumps(all_results,indent=2)+'\n')

if __name__=='__main__':main()

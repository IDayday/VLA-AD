"""Interchange two trained policies' actual commands between observation-matched recordings."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys

import numpy as np


def paired_menu(corpus,runs,root,pair_budget,seed):
    token=np.load(corpus/'TUNE/token.npy');partner=np.load(corpus/'TUNE/partners.npy');dist=np.load(corpus/'TUNE/match_distance.npy');session=np.load(corpus/'TUNE/session.npy');aux=np.load(corpus/'TUNE/aux.npy')
    rng=np.random.default_rng(seed);used=set();pairs=[]
    for a in rng.permutation(len(token)):
        if int(a) in used:continue
        for j,b in enumerate(partner[a]):
            if b<0 or int(b) in used or session[a]==session[b]:continue
            pairs.append((a,b,dist[a,j]));used.update((int(a),int(b)));break
        if len(pairs)==pair_budget:break
    models=['bc-s1','ego_distill-s1','distill-s1','within-s1','matched-s1']
    predictions={m:json.loads((runs/m/'TUNE-plans.json').read_text()) for m in models}
    idx=np.asarray([[a,b] for a,b,_ in pairs],dtype=np.int64);batch=[]
    for a,b,_ in pairs:
        shared=np.stack([predictions[m][str(token[i])] for m in models for i in (a,b)]);batch.extend([shared,shared])
    pts=np.stack(batch).astype(np.float32);tok=token[idx.ravel()];ids=np.tile(np.arange(pts.shape[1]),(len(tok),1))
    root.mkdir(parents=True,exist_ok=False)
    np.savez(root/'menus.npz',tokens=tok,candidate_ids=ids,poses=pts)
    np.savez(root/'pair-data.npz',tokens=tok.reshape(-1,2),indices=idx,sessions=session[idx],aux=aux[idx],match_distance=[d for _,_,d in pairs],models=models)
    (root/'design.json').write_text(json.dumps(dict(source=str(runs),real_commands=True,split='TUNE',seed=seed,pairs=len(pairs),metric='paired single-trajectory v1 or v2 without adjacent EC',models=models),indent=2)+'\n')


def audit(root,workers):
    def score(proto):
        with (root/(proto+'.log')).open('w') as f:
            subprocess.run([sys.executable,'-u','-B','src/score_candidates.py','--protocol',proto,'--split','TUNE','--input',str(root/'menus.npz'),'--output',str(root/proto),'--workers',str(workers),'--batch-size','32','--verify-per-scene','1'],stdout=f,stderr=subprocess.STDOUT,check=True)
    with ThreadPoolExecutor(2) as ex:list(ex.map(score,['v1','v2']))
    ds=np.load(root/'pair-data.npz');models=ds['models'];summaries={}
    for proto,field in [('v1','score'),('v2','score_no_ec')]:
        p=root/proto;names=json.loads((p/'complete.json').read_text())['metric_names'];v=np.load(p/'metrics.npy');v=v.reshape(-1,2,2*len(models),len(names));summaries[proto]={}
        for j,m in enumerate(models):
            mat=v[:,:,2*j:2*j+2,:];i=names.index(field);native=np.stack((mat[:,0,0],mat[:,1,1]),axis=1);other=np.stack((mat[:,0,1],mat[:,1,0]),axis=1);diff=native-other;d=diff[:,:,i]
            summaries[proto][str(m)]=dict(pairs=len(d),own_score=float(native[:,:,i].mean()*100),swapped_score=float(other[:,:,i].mean()*100),paired_delta=float(d.mean()*100),both_own_better_2pt=float((d.min(1)>=.02).mean()),both_swapped_better_2pt=float((d.max(1)<=-.02).mean()),one_arm_2pt=float((np.abs(d).max(1)>=.02).mean()),components={n:float(diff[:,:,j].mean()*100) for j,n in enumerate(names)})
    (root/'summary.json').write_text(json.dumps(summaries,indent=2)+'\n');print(json.dumps({k:{m:round(v['paired_delta'],3) for m,v in vals.items()} for k,vals in summaries.items()}),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--corpus',type=Path,required=True);p.add_argument('--runs',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--pairs',type=int,default=512);p.add_argument('--workers',type=int,default=24);p.add_argument('--seed',type=int,default=270470);a=p.parse_args();paired_menu(a.corpus,a.runs,a.out,a.pairs,a.seed);audit(a.out,a.workers)

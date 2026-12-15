"""Evaluate the continuous-displacement hypothesis on an independent TRAIN-only action vocabulary."""
import argparse
import json
from pathlib import Path

import numpy as np
from train_data import embedding


def main():
    p=argparse.ArgumentParser();p.add_argument('--menus',type=Path,default=Path('manifests/score-clean-4096-512'));p.add_argument('--labels',type=Path,default=Path('results/clean-labels'));p.add_argument('--output',type=Path,required=True);p.add_argument('--seed',type=int,default=270425);p.add_argument('--ridge',type=float,default=.15);p.add_argument('--margin',type=float,default=.15);args=p.parse_args()
    rng=np.random.default_rng(args.seed);menus=np.load(args.menus/'TRAIN.npz');bank=embedding(np.load(args.menus/'BANK.npz')['poses'])/np.sqrt(8);expert=embedding(menus['gt'])/np.sqrt(8)
    info=json.loads((args.labels/'complete.json').read_text());pairs=np.unique(menus['pair_id']);output={};table=[]
    q=[]
    for protocol,col in [('v1','score'),('v2','score_no_ec')]:
        scores=np.load(args.labels/(protocol+'-TRAIN.npy'),mmap_mode='r');idx=info['cohorts'][protocol+'-TRAIN']['metric_names'].index(col);q.append(scores[...,idx])
    q=np.stack(q,axis=-1);sessions=menus['sessions'];act=menus['candidate_ids'];ids=menus['pair_id'];records=[]
    for j in pairs:
        i0,i1=np.flatnonzero(ids==j)
        if sessions[i0]==sessions[i1] or not np.array_equal(act[i0],act[i1]):raise ValueError('Inconsistent matched action design')
        features=bank[act[i0]];values=q[[i0,i1]].astype(np.float64)
        for kind in ['random_ids','geometric_tail']:
            if kind=='random_ids':
                perm=rng.permutation(len(features))
            else:
                # Hold out the distant half along a reproducible random trajectory direction.
                v=rng.normal(size=features.shape[-1]);perm=np.argsort(features@v)
            n=len(perm)//2;fit,test=perm[:n],perm[n:];xf=features[fit].astype(np.float64);xf-=xf.mean(0)
            target=values[0]-values[1];yf=target[fit]-target[fit].mean(0);g=np.linalg.solve(xf.T@xf + args.ridge*np.eye(xf.shape[-1]),xf.T@yf)
            a,b=np.triu_indices(len(test),1);a,b=test[a],test[b];direction=features[a]-features[b];gaps=values[:,a]-values[:,b];truth=gaps[0]-gaps[1]
            pred=direction@g;demonstration=(direction@(expert[i0]-expert[i1]))[:,None];material=np.abs(truth)>=args.margin;rev=(gaps[0]*gaps[1]<0)&(np.abs(gaps).min(0)>=args.margin)
            for index,protocol in enumerate(['v1','v2']):
                row=dict(pair=int(j),session0=str(sessions[i0]),session1=str(sessions[i1]),holdout=kind,protocol=protocol,n=len(a),reversal=int(rev[:,index].sum()),material=int(material[:,index].sum()))
                for name,est in [('fit',pred[:,index]),('demo',demonstration[:,0])]:
                    for group,mask in [('material',material[:,index]),('reversal',rev[:,index])]:
                        score=est[mask]*truth[mask,index];row[name+'_'+group+'_correct']=float((score>0).sum()+.5*(score==0).sum())
                records.append(row)
    for kind in ['random_ids','geometric_tail']:
        for proto in ['v1','v2']:
            subset=[r for r in records if r['protocol']==proto and r['holdout']==kind];seen=set();ind=[]
            for i in rng.permutation(len(subset)):
                item=subset[i];s0,s1=item['session0'],item['session1']
                if {s0,s1}.isdisjoint(seen):ind.append(item);seen.update((s0,s1))
            for sample,rows in [('all',subset),('session_disjoint',ind)]:
                totals={key:sum(row[key] for row in rows) for key in ['n','reversal','material','fit_material_correct','fit_reversal_correct','demo_material_correct','demo_reversal_correct']}
                for k in ('fit','demo'):
                    for g in ('material','reversal'):totals[k+'_'+g+'_accuracy']=totals[k+'_'+g+'_correct']/max(1,totals[g])
                totals.update(pairs=len(rows),reversal_rate=totals['reversal']/totals['n']);output[f'{kind}_{proto}_{sample}']=totals
    args.output.mkdir(parents=True,exist_ok=False);(args.output/'summary.json').write_text(json.dumps(output,indent=2)+'\n')
    import csv
    with (args.output/'pairs.csv').open('w',newline='') as fh:
        w=csv.DictWriter(fh,fieldnames=records[0]);w.writeheader();w.writerows(records)
    print(json.dumps(output),flush=True)


if __name__=='__main__':main()

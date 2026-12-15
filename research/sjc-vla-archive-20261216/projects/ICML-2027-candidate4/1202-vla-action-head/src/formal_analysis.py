"""Reconstruct frozen official scores and paired recording-level and two-stage-group intervals."""
import argparse
import csv
import gzip
import json
from pathlib import Path
import numpy as np
from freeze_final import DEST
from score_navsim import BINDING,HARD_MAPPING
from score_pack import digest

def native_scores(folder):
    with gzip.open(folder/'per-scene.csv.gz','rt') as f:
        data=list(csv.DictReader(f))
    return {r['token']:r for r in data}

def cluster(x,groups):
    unique,inv=np.unique(groups,return_inverse=True)
    cnt=np.bincount(inv);total=np.bincount(inv,weights=x)
    rng=np.random.default_rng(270861)
    samples=rng.integers(len(unique),size=(5000,len(unique)));sim=total[samples].sum(1)/cnt[samples].sum(1)
    return dict(mean=float(x.mean()),ci95=np.quantile(sim,[.025,.975]).tolist(),clusters=len(unique),n=len(x))

def two_stage(raw,mapping):
    result=[]
    for a,b,pairs in mapping.values():
        def second(idx):
            rows=[raw[x[idx]] for x in pairs];w=np.array([float(it['weight']) for it in rows]);s=np.array([float(it['score']) for it in rows])
            if w.sum()==0:return np.nan
            return float(np.dot(w,s)/w.sum())
        result.append(.5*(float(raw[a]['score'])*second(0)+float(raw[b]['score'])*second(1)))
    return np.array(result)*100

def run(scope,out):
    sel=json.loads((DEST/'selection.json').read_text())
    meta=json.loads(BINDING.read_text());mapping=json.loads(HARD_MAPPING.read_text())
    test=set(r['token'] for r in meta['TEST']);hard=set(r['token'] for r in meta['NAVHARD'])
    report={}
    for v in scope:
        root=Path('results/frozen-primary-v1')/v;record=json.loads((root/'complete.json').read_text())
        models=record['models'];members=sorted(models);stat={}
        bound=meta['TEST'] if v!='navhard' else meta['NAVHARD']
        base=sorted(r['token'] for r in bound)
        session={r['token']:r['log_name'].rsplit('_',2)[0] for r in bound}
        if v=='navhard':units=np.array(list(mapping));group=np.array([session[a] for a,b,pp in mapping.values()])
        else:units=np.array(base);group=np.array([session[t] for t in units])
        for name in members:
            raw=native_scores(root/name)
            if set(base)!=set(raw):raise ValueError("Wrong official per-scene labels")
            if v=='navhard':x=two_stage(raw,mapping)
            else:x=np.array([float(raw[t]['score'])*100 for t in units])
            if not np.isfinite(x).all() or abs(np.mean(x)-models[name]['value'])>2e-7:raise ValueError(f"Cannot reproduce official {v} {name} {x.mean()} {models[name]['value']}")
            stat[name]=x
        pname=sel['primary_name'];cname=sel['control_name'];n=len(sel['primary']['seeds'])
        a=np.stack([stat[f'primary-s{i}'] for i in range(1,n+1)])
        b=np.stack([stat[f'matched-control-s{i}'] for i in range(1,n+1)])
        contrasts={'point_minus_published':stat[pname]-stat['public-il'],'point_minus_control':stat[pname]-stat[cname],
            'seed_mean_minus_control':(a-b).mean(0),'seed_mean_minus_published':a.mean(0)-stat['public-il']}
        entries={}
        for name,value in contrasts.items():
            entries[name]={'recording':cluster(value,group)}
            if v=='navhard':entries[name]['evaluation_group']=cluster(value,np.arange(len(value)))
        report[v]=dict(score_receipt_sha256=digest(root/'complete.json'),scenes=record['scenes'],groups=record['groups'],
                       recording_count=len(set(group)),primary=pname,control=cname,all_scores={n:models[n]['value'] for n in members},
                       primary_metrics=models[pname]['metric_values'],control_metrics=models[cname]['metric_values'],public_metrics=models['public-il']['metric_values'],
                       primary_seed_mean=float(a.mean()),control_seed_mean=float(b.mean()),paired=entries)
    result=dict(scope='frozen primary study',selection_sha256=digest(DEST/'selection.json'),common_TEST_NavHard_tokens=len(test&hard),
                protocols=report,uncertainty='5000 recording-block bootstrap samples; groups additionally resampled on NavHard; training seeds paired before bootstrapping')
    out.write_text(json.dumps(result,indent=2)+'\n')
    print({v:[round(p['all_scores'][p['primary']],3),p['paired']['point_minus_control']['recording']['ci95']] for v,p in report.items()})
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--protocol',action='append',choices=('v1','v2','navhard'));p.add_argument('--out',type=Path,required=True);a=p.parse_args();run(a.protocol or ['v1','v2','navhard'],a.out)

"""Open the frozen spatial policies on the same previously opened conventional confirmation panel."""
import argparse
from datetime import datetime,timezone
from pathlib import Path
import numpy as np

from pack_labels import atomic_json
from paired_results import contrast,load_records
from residual_panel import ROOT,read,sha

SRC=ROOT/'evidence/native/spatial_vlm-confirmation-v1'
MECH=ROOT/'evidence/native/confirmation-controls-v1'
OUT=ROOT/'results/spatial-confirmation-v1'
SPEC=ROOT/'configs/spatial_vlm-formal-v1/policy-specs.json'
PANEL=ROOT/'evidence/native/tune-panels/confirmation.json'
FAMILIES=('projected','command','global','mirrored')
SEEDS=(1202,1203,1204)


def cross(path_a,names_a,path_b,names_b,sessions):
    left=[load_records(path_a,n)[1] for n in names_a]
    right=[load_records(path_b,n)[1] for n in names_b]
    tok=sorted(sessions)
    values=[]
    for a,b in zip(left,right,strict=True):
        if set(a)!=set(tok) or set(b)!=set(tok):raise ValueError('Nonidentical measurement coverage')
        values.append(np.array([[float(a[t]['score']),float(b[t]['score'])] for t in tok]))
    values=np.asarray(values)
    sess,ix=np.unique([sessions[t] for t in tok],return_inverse=True)
    delta=values[:,:,0]-values[:,:,1];sums=np.bincount(ix,weights=delta.mean(0));counts=np.bincount(ix)
    sample=np.random.default_rng(20261202).integers(len(sess),size=(4000,len(sess)))
    boot=sums[sample].sum(1)/counts[sample].sum(1)
    return {'arm':float(values[:,:,0].mean()),'control':float(values[:,:,1].mean()),'difference':float(delta.mean()),
            'ci95':np.quantile(boot,[.025,.975]).tolist(),'seed_differences':delta.mean(1).tolist()}


def main():
    if read(SRC/'COVERAGE.json')['status']!='PASS':raise ValueError('Missing spatial confirmation coverage')
    version=read(ROOT/'configs/spatial_vlm-formal-v1/PASS.json')
    if sha(SPEC)!=version['spec_sha256'] or version['policy_count']!=16:raise ValueError('Unexpected formal freeze')
    OUT.mkdir(parents=True,exist_ok=True)
    access=OUT/'first-access.json'
    if not access.exists():atomic_json(access,{'opened_utc':datetime.now(timezone.utc).isoformat(),'spec_sha256':sha(SPEC),
         'public_scope':'TUNE confirmation newly opened for spatial arm; conventional reductions seen previously'})
    raw=read(PANEL)['tokens']
    source=read(ROOT/'cache/vlm-manifests/TUNE.json')['rows']
    all_sessions={r['token']:r['session'] for r in source}
    sessions={t:all_sessions[t] for t in raw}
    if len(raw)!=15859 or len(set(sessions.values()))!=26:raise ValueError('Confirmation split changed')
    result={}
    for v in ('v1.1','v2.2'):
        src=SRC/v;w=read(src/'summary.json')['policies'];known=MECH/v
        groups={m:[f'spatial_vlm-{m}-s{s}' for s in SEEDS] for m in FAMILIES}
        ens={m:[f'spatial_vlm-{m}-ensemble'] for m in FAMILIES}
        scores={}
        for m,names in groups.items():
            seeds=[float(w[n]['metrics']['score']) for n in names]
            scores[m]={'seeds':seeds,'mean':sum(seeds)/len(seeds),'ensemble':float(w[ens[m][0]]['metrics']['score'])}
        measures={}
        for name,representation in [('singles',groups),('ensembles',ens)]:
            for m in ('command','global','mirrored'):
                measures[name+'/projected-'+m]=contrast(src,representation['projected'],representation[m],sessions,np.random.default_rng(12022026),4000)['metrics']
            old=[f'front--executed-topk-s{s}--direct-k64' for s in SEEDS] if name=='singles' else ['front--executed-topk-ensemble--direct-k64']
            measures[name+'/projected-conventional']=cross(src,representation['projected'],known,old,sessions)
        result[v]={'scores':scores,'paired':measures}
        print(v,{m:(round(100*x['mean'],3),round(100*x['ensemble'],3)) for m,x in scores.items()},
              'projected-command',measures['singles/projected-command']['score'],flush=True)
    atomic_json(OUT/'summary.json',{'status':'PASS','tokens':15859,'recordings':26,'versions':result,'spec':sha(SPEC),'units':'fraction'})


if __name__=='__main__':main()

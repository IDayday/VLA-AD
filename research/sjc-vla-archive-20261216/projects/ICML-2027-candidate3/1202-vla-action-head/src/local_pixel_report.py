"""Estimate paired geometry effects after intervening on local image content."""
import numpy as np

from local_pixel_effect import CONTENTS,FITS,MASKS,PANEL,READS,ROOT,SEEDS,policy_name
from pack_labels import atomic_json
from paired_results import load_records
from residual_panel import read,sha

NATIVE=ROOT/'evidence/native/local-pixel-dev-v1'
OUT=ROOT/'results/local-pixel-dev-v1.json'


def cluster(x,group,sampled):
    rows=x.mean(axis=0)
    n=len(set(group));sums=np.bincount(group,weights=rows,minlength=n);sizes=np.bincount(group,minlength=n)
    draw=sums[sampled].sum(1)/sizes[sampled].sum(1)
    return {'value':float(rows.mean()),'ci95':np.quantile(draw,[.025,.975]).tolist(),'seed_values':x.mean(1).tolist()}


def main():
    tested=read(NATIVE/'PASS.json')
    if tested['status']!='PASS':raise ValueError('Native scoring must finish')
    tok=read(PANEL)['tokens']
    sessions={r['token']:r['session'] for r in read(ROOT/'cache/vlm-manifests/TUNE.json')['rows']}
    records,groups=np.unique([sessions[t] for t in tok],return_inverse=True)
    samples=np.random.default_rng(20261202).integers(len(records),size=(4000,len(records)))
    if (len(tok),len(records))!=(1577,6):raise ValueError('Incorrect registered population')
    outcome={};pre=[]
    for ver in ('v1.1','v2.2'):
        path=NATIVE/ver;cols={}
        for fit in FITS:
            for geom in READS:
                for content in CONTENTS:
                    for mask in MASKS:
                        arr=[]
                        for seed in SEEDS:
                            _,rows=load_records(path,policy_name(fit,seed,geom,content,mask))
                            if set(tok)!=set(rows):raise ValueError('Score rows changed')
                            arr.append([float(rows[t]['score']) for t in tok])
                        cols[fit,geom,content,mask]=np.array(arr)
        effects={};interaction={};absolute={}
        for fit in FITS:
            for mask in MASKS:
                diff={}
                for c in CONTENTS:
                    v=cols[fit,'projected',c,mask]-cols[fit,'command',c,mask]
                    diff[c]=v;effects[f'{fit}/{mask}/{c}']=cluster(v,groups,samples)
                    for geom in READS:absolute[f'{fit}/{mask}/{geom}/{c}']=cluster(cols[fit,geom,c,mask],groups,samples)
                for c in ('mean','shifted'):
                    v=diff['real']-diff[c]
                    interaction[f'{fit}/{mask}/real-minus-{c}']=cluster(v,groups,samples)
                    if fit=='projected' and mask=='original' and c=='mean':pre.append(v)
        outcome[ver]={'scores':absolute,'within_weight_read_effects':effects,'content_by_geometry_interaction':interaction}
    primary=cluster(np.mean(pre,axis=0),groups,samples)
    atomic_json(OUT,{'status':'PASS','units':'fraction','rows':len(tok),'sessions':len(records),'seeds':list(SEEDS),
                'native_sha':sha(NATIVE/'PASS.json'),'primary_mean_v1_v2':primary,'versions':outcome})
    print(primary,flush=True)


if __name__=='__main__':main()

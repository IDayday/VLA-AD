"""Recompute the preregistered local appearance-by-geometry interaction on the confirmation recordings."""
import itertools
import numpy as np
from local_pixel_effect import FITS,SEEDS,READS,CONTENTS,MASKS,policy_name
from local_pixel_report import cluster
from local_pixel_replication import PANEL
from paired_results import load_records
from pack_labels import atomic_json
from residual_panel import ROOT,read,sha


def run():
    src=ROOT/'evidence/native/local-pixel-confirm-v1';tok=read(PANEL)['tokens']
    if read(src/'PASS.json')['status']!='PASS':raise ValueError('Native replication incomplete')
    sessions={r['token']:r['session'] for r in read(ROOT/'cache/vlm-manifests/TUNE.json')['rows']}
    nbr,idx=np.unique([sessions[t] for t in tok],return_inverse=True)
    if (len(tok),len(nbr))!=(15859,26):raise ValueError('Incomplete independent population')
    sampled=np.random.default_rng(20261202).integers(len(nbr),size=(4000,len(nbr)));focus=[];vers={}
    for v in ('v1.1','v2.2'):
        cols={}
        for fit,g,c,m in itertools.product(FITS,READS,CONTENTS,MASKS):
            rows=[]
            for s in SEEDS:
                _,d=load_records(src/v,policy_name(fit,s,g,c,m))
                if set(d)!=set(tok):raise ValueError('Different driving scenes')
                rows.append([float(d[t]['score']) for t in tok])
            cols[fit,g,c,m]=np.asarray(rows)
        effects={};interactions={}
        for fit,m in itertools.product(FITS,MASKS):
            differences={c:cols[fit,'projected',c,m]-cols[fit,'command',c,m] for c in CONTENTS}
            for c,d in differences.items():effects[f'{fit}/{m}/{c}']=cluster(d,idx,sampled)
            for c in ('mean','shifted'):
                delta=differences['real']-differences[c]
                interactions[f'{fit}/{m}/real-minus-{c}']=cluster(delta,idx,sampled)
                if (fit,m,c)==('projected','original','mean'):focus.append(delta)
        vers[v]={'within_weight_read_effects':effects,'content_by_geometry_interaction':interactions}
    prim=cluster(np.mean(focus,axis=0),idx,sampled)
    atomic_json(ROOT/'results/local-pixel-confirmation-v1.json',{'status':'PASS','rows':len(tok),'sessions':len(nbr),
                'primary_mean_v1_v2':prim,'versions':vers,'protocol':sha(ROOT/'notes/local-pixel-confirmation.md'),'native':sha(src/'PASS.json')})
    print('estimated',prim,flush=True)


if __name__=='__main__':run()

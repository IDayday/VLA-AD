"""Exact support sensitivity as the available donor path is lengthened."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from analyze import summarize

root=Path(__file__).resolve().parents[1]
z=np.load(root/"delivery/replication/qwen-navtest-pairs.npz",allow_pickle=False)
keys=z['token'];logs=pd.Series(z['log'],index=keys)
sessions=logs.str.replace(r"_\d+_\d+$","",regex=True)
distance={}
for k in ("supervised","reinforced"):
    p=z[k][:,:,:2]
    distance[k]=np.cumsum(np.linalg.norm(np.diff(p,axis=1,prepend=np.zeros_like(p[:,:1])),axis=-1),axis=1)
v1=pd.read_csv(root/"results/analysis-main/scene-metrics.csv.gz",dtype={"token":str}).set_index("token").loc[keys]
v2={k:pd.read_csv(root/f"results/v2/dlc-qwen-test-20261122/{k}.csv.gz",dtype={"token":str}).set_index("token").loc[keys]
    for k in ("aa","bb","ext_ab","ext_ba")}
ordered=v2['aa'].sort_values(['log_name','start_time'])
has_prev=ordered.two_frame_extended_comfort.notna()
out={}
for ix in (7,8,9):
    domains={}
    for label,a,b in [('ab','supervised','reinforced'),('ba','reinforced','supervised')]:
        valid=pd.Series(distance[b][:,7]<=distance[a][:,ix]+1e-8,index=keys)
        previous=valid.loc[ordered.index].groupby(ordered.log_name).shift(1)
        affected=(has_prev&(previous==False)).loc[keys]
        domains[label]={1:valid,2:valid&~affected}
    for protocol in (1,2):
        def v(key):return v1[key+'.score'] if protocol==1 else v2[key].score
        ab,ba=v('ext_ab'),v('ext_ba')
        sab,sba=[domains[k][protocol] for k in ('ab','ba')]
        delta=v('bb')-v('aa')
        lo=.5*(ba.where(sba,0)-v('aa')+v('bb')-ab.where(sab,1))
        hi=.5*(ba.where(sba,1)-v('aa')+v('bb')-ab.where(sab,0))
        st=summarize(pd.DataFrame(dict(geometry_lo=lo,geometry_hi=hi,clock_lo=delta-hi,clock_hi=delta-lo)),sessions)
        out[f'v{protocol}-{(ix+1)*.5}']=dict(n=len(keys),joint=int((sab&sba).sum()),summary=st)
(root/"results/support-curve.json").write_text(json.dumps(out,indent=2))
for key,r in out.items():print(key,r['joint'],[round(x['mean']*100,2) for x in r['summary'].values()])

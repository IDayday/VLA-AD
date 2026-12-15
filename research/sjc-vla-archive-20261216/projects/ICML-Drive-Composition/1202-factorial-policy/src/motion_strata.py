"""Describe speed-conditioned motion and score changes without selecting scenes by outcomes."""
from pathlib import Path
import gzip,json
import pandas as pd
import numpy as np
from analyze import summarize
root=Path(__file__).resolve().parents[1]/"results"
p=root/"projection/clock-v2-test"
inputs={}
for f in (p/"inputs").glob("*.jsonl.gz"):
    for r in map(json.loads,gzip.open(f,"rt")):inputs[r["token"]]=np.linalg.norm(r["twist"][:2])
d=pd.read_csv(root/"motion-quality/physical.csv.gz",dtype={'token':str})
a=d[d.arm=='anchored'].set_index('token').sort_index();b=d[d.arm=='bb'].set_index('token').sort_index()
g=b.log.str.replace(r"_\d+_\d+$","",regex=True)
v=pd.Series(inputs).reindex(b.index)
phys=a.tracker_p95_abs_long_jerk-b.tracker_p95_abs_long_jerk
assert v.notna().all() and g.index.equals(phys.index)
vals=pd.DataFrame({'long_jerk_delta':phys,'speed_delta':a.tracker_mean_long_velocity-b.tracker_mean_long_velocity,
                   'lower_jerk':(phys<-1e-6).astype(float),'higher_jerk':(phys>1e-6).astype(float)})
for version in (1,2):
    path=root/f"projection/clock-v{version}-test"
    dct={k:pd.read_csv(path/(k+".csv.gz"),dtype={'token':str}).set_index('token').loc[b.index] for k in ('anchored','bb')}
    for metric in ['score','no_at_fault_collisions','ego_progress','time_to_collision_within_bound']:
        vals[f'v{version}_{metric}_delta']=dct['anchored'][metric]-dct['bb'][metric]
out={}
for label,mask in [('all',v>=0),('below_0.5',v<.5),('0.5_to_5',(v>=.5)&(v<5)),('5_to_10',(v>=5)&(v<10)),('at_least_10',v>=10)]:
    out[label]={'scenes':int(mask.sum()),'recordings':int(g[mask].nunique()),'stats':summarize(vals[mask],g[mask])}
    print(label,out[label]['scenes'],*(round(out[label]['stats'][k]['mean'],3) for k in ('long_jerk_delta','lower_jerk','v2_score_delta')))
(root/"motion-quality/speed-strata.json").write_text(json.dumps(out,indent=2))

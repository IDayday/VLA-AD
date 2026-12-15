"""Compare the strict reference to archived first-seed wide trajectories and official scores."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
from checkpoint import TASK,read,digest,save,now
from native_cohorts import REC
from persistent_full import BASE
from persistent_launch import WORK

def main():
    historical=TASK.parent/'1126-navsim-adaptation/work/full'
    canonical=TASK/'records'/BASE/'persistent-full'
    new=WORK/BASE/'predictions';main_seed=20261121
    items=list(historical.glob('part-*/predictions/rank-*/*.json'))
    assert len(items)==len({f.stem for f in items})==12146
    def compare(f):
        a,b=read(f),read(new/f.name)
        assert a['token']==b['token']==f.stem and b['seeds']==[main_seed] and a['seeds'].count(main_seed)==1
        delta=np.array(a['plans'][a['seeds'].index(main_seed)])-np.array(b['plans'][0])
        assert delta.shape==(8,3) and np.isfinite(delta).all()
        return float(abs(delta).max())
    with ThreadPoolExecutor(4) as ex:err=np.fromiter(ex.map(compare,items),float,count=len(items))
    score={}
    for v in (1,2):
        x=pd.read_csv(historical/f'v{v}-paired.csv',dtype={'token':str})
        x=x[x.seed==main_seed].set_index('token').sort_index()
        y=pd.read_csv(canonical/f'v{v}-paired.csv',dtype={'token':str}).set_index('token').sort_index()
        assert x.index.equals(y.index) and len(y)==12146
        d=abs(x.new-y.score)
        score[str(v)]=dict(legacy_mean=float(100*x.new.mean()),pure_mean=float(100*y.score.mean()),
                     max_abs_difference=float(d.max()),exact_1e_12=int((d<1e-12).sum()))
    save(REC/'WIDE-REPLAY.json',dict(status='accepted',utc=now(),version=BASE,seed=main_seed,cases=len(err),
         matched_eight_waypoints=int((err==0).sum()),maximum_absolute_coordinate_difference=float(err.max()),
         scientific_receipt=digest(canonical/'ACCEPTED.json'),official_scores=score))
if __name__=='__main__':main()

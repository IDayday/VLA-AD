"""Compare original and accepted plans on the same four-second horizon at native, submission and execution stages."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import median
import numpy as np
from state import DATA,WORK3,read,write,case,original,SEEDS
from core_packs import source

def compare(args):
    t,p=args;chosen=p['chosen'];d=Path(chosen['path']);fmt=chosen['format']
    dst=DATA/'paired-motion'/f'{t}.json'
    if dst.exists():
        previous=read(dst)
        if previous['path']==str(d):return previous
    base=read(WORK3/'evidence'/t/'ready.json');c=case(t)
    combined=None if fmt=='v1' else read(d/'inference.json')['runs'];rows={}
    for seed in SEEDS:
        k=str(seed)
        a=base['trajectories'][k];b=source(d,fmt,seed);old=original(c,seed)
        new=read(d/f'{seed}.inference.json') if fmt=='v1' else combined[k]
        assert old['expert_noise_sha256']==new['expert_noise_sha256']
        na=np.asarray(old['native_trajectory'])[:40];nb=np.asarray(new['native_trajectory'])[:40]
        sa=np.asarray(a['simulated_poses']);sb=np.asarray(b['simulated_poses'])
        assert len(sa)==len(sb)==41 and len(na)==len(nb)==40
        dnat=np.linalg.norm(na[:,:2]-nb[:,:2],axis=1);dsim=np.linalg.norm(sa[:,:2]-sb[:,:2],axis=1)
        timing=[v for v in a['simulated_events'].values() if isinstance(v,(int,float)) and 0<=v<=4.]
        if isinstance(a.get('first_ttc_s'),(int,float)) and 0<=a['first_ttc_s']<=4:timing.append(a['first_ttc_s'])
        event=min(timing) if timing else None
        idx=40 if event is None else max(0,int(round(10*event))-1);angle=sa[idx,2]
        xy=sb[idx,:2]-sa[idx,:2];arc_a=np.r_[0,np.cumsum(np.linalg.norm(np.diff(sa[:,:2],axis=0),axis=1))]
        arc_b=np.r_[0,np.cumsum(np.linalg.norm(np.diff(sb[:,:2],axis=0),axis=1))]
        rows[k]=dict(native_max_xy_m_0p1_to_4s=float(dnat.max()),submission_max_xy_m_eight_points=float(dnat[4::5].max()),
                     executed_max_xy_m_0_to_4s=float(dsim.max()),executed_max_xy_m_same_eight_points=float(dsim[5::5].max()),
                     first_discrete_baseline_risk_s=event,comparison_s=idx*.1,
                     executed_at_comparison_forward_left_m=(xy@np.array([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]])).tolist(),
                     executed_travel_delta_at_comparison_m=float(arc_b[idx]-arc_a[idx]),executed_travel_delta_at_4s_m=float(arc_b[-1]-arc_a[-1]),
                     executed_speed_at_4s_mps={'original':float(5*(arc_a[-1]-arc_a[-3])),'corrected':float(5*(arc_b[-1]-arc_b[-3]))})
    rec=dict(token=t,path=str(d),by_seed=rows);write(dst,rec);return rec
def main():
    pairs=read(DATA/'accepted-pairs.json')
    with ThreadPoolExecutor(3) as pool:records=list(pool.map(compare,pairs.items()))
    means={};small={}
    for col in ['native_max_xy_m_0p1_to_4s','submission_max_xy_m_eight_points','executed_max_xy_m_0_to_4s','executed_max_xy_m_same_eight_points']:
        maxima=[max(v[col] for v in r['by_seed'].values()) for r in records]
        means[col]=median(maxima);small[col]=sum(v<=.1 for v in maxima)
    write(DATA/'paired-motion-summary.json',dict(n=len(records),aggregation='Take the maximum over the three noises in each scene, then the median across scenes.',
          median_scene_maximum=means,number_of_scenes_with_all_seeds_at_most_10cm=small,
          entries={r['token']:str(DATA/'paired-motion'/f'{r["token"]}.json') for r in records}))
    print(len(records),means,small,flush=True)
if __name__=='__main__':main()

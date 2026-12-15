"""Make same-road and same-time motion comparisons for the independent core-action review."""
import numpy as np
from state import DATA,WORK3,read,write,case,SEEDS
from pathlib import Path
def source(path,fmt,seed):
    k=str(seed)
    if fmt=='v1':return read(path/f'{seed}.score.json')
    if fmt=='v2':return read(path/'score.json')['runs'][k]
    return read(path/'scoring.json')[k]
def track(row,base=None):
    x=np.asarray(row['simulated_poses']);v=np.hypot(*np.diff(x[:,:2],axis=0).T)*10
    s=np.r_[0,np.cumsum(v/10)]; ticks=np.arange(5,41,5)
    def rounded(a):return np.round(a,3).tolist()
    res={'xy_at_0p5_to_4s_m':rounded(x[ticks,:2]),'heading_at_0p5_to_4s_deg':rounded(np.rad2deg(x[ticks,2])),
         'speed_at_0p5_to_4s_mps':rounded(v[ticks-1]),'travel_at_0p5_to_4s_m':rounded(s[ticks]),
         'events':row.get('simulated_events'),'first_ttc_s':row.get('first_ttc_s'),'metrics':row['metrics']}
    if base is not None:
        b=np.asarray(base['simulated_poses']);arc=np.r_[0,np.cumsum(np.linalg.norm(np.diff(b[:,:2],axis=0),axis=1))]
        offsets=[]
        for i in ticks:
            if s[i]>arc[-1]+1e-6:offsets.append(None);continue
            xy=np.array([np.interp(s[i],arc,b[:,j]) for j in (0,1)])
            h=np.interp(s[i],arc,np.unwrap(b[:,2]));offsets.append(round(float((x[i,:2]-xy)@[-np.sin(h),np.cos(h)]),3))
        res['left_of_original_at_same_driven_distance_m']=offsets
    return res
def make(t,p,dest):
    e=read(WORK3/'evidence'/t/'ready.json');path=Path(p['chosen']['path']); shape=p['chosen']['style'];runs={}
    for seed in SEEDS:
        k=str(seed);b=e['trajectories'][k];s=source(path,p['chosen']['format'],seed)
        runs[k]={'base':track(b),'new':track(s,b)}
    write(dest,dict(token=t,path=str(path),original=shape['original'],corrected=shape['corrected'],
          raw_review=p['review'],image_dir=e['image_dir'],navigation=e['input']['navigation'],
          initial_speed_mps=float(np.linalg.norm(np.asarray(e['ego_velocity'])[-1,:2])),runs=runs))
if __name__=='__main__':
    for t,p in read(WORK3/'accepted-pairs.json').items():make(t,p,DATA/'core-packs'/f'{t}.json')

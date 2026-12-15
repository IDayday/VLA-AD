"""Rank text-conditioned, officially executed trajectories by the worst drivable-boundary violation on all noises."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
import math
import numpy as np
from state import DATA,WORK3,SEEDS,read,write
from summary import allowed_review_option
from boundary_search import engine,geometry,mapcorners
def spatial(track,cache,area):
    import shapely
    from shapely.ops import nearest_points
    from shapely.geometry import Point
    poses,corners=mapcorners.pose_corners(track,cache)
    pts=shapely.points(corners);outside=~shapely.covers(area,pts)
    outside_count=int(outside.any(axis=1).sum())
    if not outside_count:return dict(depth_m=0.,outside_frames=0)
    distances=np.zeros(outside.shape);distances[outside]=shapely.distance(pts[outside],area)
    i,j=np.unravel_index(np.argmax(distances),distances.shape)
    angle=poses[i,2];rot=np.array([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]])
    pt=corners[i,j];nearest=np.array(nearest_points(Point(*pt),area)[1].coords[0])
    required=(nearest-pt)@rot;position=(pt-poses[i,:2])@rot
    location=('front' if position[0]>0 else 'rear')+('_left' if position[1]>0 else '_right')
    xy=np.array(track['simulated_poses']);dist=float(np.linalg.norm(np.diff(xy[:i+1,:2],axis=0),axis=1).sum())
    return dict(depth_m=round(float(distances[i,j]),6),outside_frames=outside_count,first_s=.1*float(np.flatnonzero(outside.any(axis=1))[0]),
                worst_s=round(.1*float(i),1),worst_travel_m=round(dist,3),corner=location,
                required_forward_left_m=np.round(required,5).tolist())
def process(item):
    t,meta=item;dst=DATA/'exact-boundaries'/f'{t}.json'
    if dst.exists():return read(dst)['status']
    e=read(WORK3/'evidence'/t/'ready.json');orig=e['scores']
    if all(z['drivable_area_compliance']>=1 for z in orig.values()):
        write(dst,{'token':t,'status':'original_DAC_all_clear'});return 'not_dac'
    engine()
    ref,area,_=geometry(t);review=read(Path(meta['prior_review']));rows=[]
    def examine(p,text,details,score):
        per={}
        for k,track in details.items():
            m=score[k]
            if m['no_at_fault_collisions']<orig[k]['no_at_fault_collisions'] or m['drivable_area_compliance']<orig[k]['drivable_area_compliance']:return
            per[k]=spatial(track,ref,area) if m['drivable_area_compliance']<1 else {'depth_m':0.,'outside_frames':0}
        d=max(v['depth_m'] for v in per.values());summed=sum(v['outside_frames'] for v in per.values())
        rows.append({'path':p,'text':text,'max_depth_m':d,'total_outside_seed_frames':summed,'by_seed':per,
                     'scores':{k:v['score'] for k,v in score.items()}})
    examine('original',e['reasoning'],e['trajectories'],orig)
    for root in (DATA,WORK3):
        for f in (root/'jobs'/t).glob('*/decision.json'):
            d=read(f)
            if not d['safe']:continue
            sty=d['style']
            if root==WORK3 and not allowed_review_option({'path':str(f.parent),'format':'v3','style':sty},review):continue
            if root==DATA:
                a=DATA/'audit'/t/f'{f.parent.name}.json'
                if a.exists() and read(a)['verdict']=='exclude':continue
            examine(str(f.parent),sty['corrected'],read(f.with_name('scoring.json')),d['scores'])
    if not rows:return 'no_rows'
    rank=sorted(rows,key=lambda r:(r['max_depth_m'],r['total_outside_seed_frames'],-sum(r['scores'].values())))
    before=rows[0];best=rank[0]
    result={'token':t,'group':meta['group'],'status':'evaluated','n_official':len(rows)-1,'baseline':before,
            'closest':rank[:4],'reduction_m':before['max_depth_m']-best['max_depth_m']}
    write(dst,result);return 'evaluated'
def main():
    env=read(DATA/'response-envelope-index.json');roster=read(DATA/'roster.json');A=read(DATA/'accepted-pairs.json')
    order=sorted(env['rows'],key=lambda x:(x['n_seeds_ever_high'],-x['upper_mean']))
    tasks=[(r['token'],roster[r['token']]) for r in order if r['token'] not in A]
    with ProcessPoolExecutor(2) as pool:
        counts=Counter()
        for i,s in enumerate(pool.map(process,tasks)):
            counts[s]+=1
            if i%25==0:print(i,counts,flush=True)
    print('completed',counts)
if __name__=='__main__':main()

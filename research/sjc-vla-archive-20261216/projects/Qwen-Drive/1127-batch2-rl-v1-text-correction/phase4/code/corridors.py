"""Identify real alternative lane choices by checking vehicle footprint on adjacent polygons in the same scene."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import numpy as np
from state import DATA,WORK3,read,write,SEEDS
from boundary_search import engine,geometry,mapcorners

def check(item):
    t,opts=item;dst=DATA/'corridors'/f'{t}.json'
    if dst.exists():return read(dst)['status']
    engine()
    from nuplan.common.maps.maps_datatypes import SemanticMapLayer
    from shapely.geometry import Point,Polygon
    cache,_,_=geometry(t);dm=cache.drivable_area_map
    lanes=dm.get_indices_of_map_type([SemanticMapLayer.LANE]);anchor=cache.ego_state.rear_axle
    start=Point(anchor.x,anchor.y);local_polygon={i:dm[dm.tokens[i]] for i in lanes if dm[dm.tokens[i]].distance(start)<55.}
    initial=[i for i,p in local_polygon.items() if p.covers(start)]
    if not initial:write(dst,{'token':t,'status':'starts_outside_map_lane'});return 'no_initial'
    origin=max(initial,key=lambda k:local_polygon[k].boundary.distance(start));a=local_polygon[origin];initial_id=dm.tokens[origin]
    nearby={i:p for i,p in local_polygon.items() if i!=origin and a.boundary.intersection(p.boundary.buffer(.16)).length>=6 and p.intersection(a).area<.12*min(p.area,a.area)}
    if not nearby:write(dst,{'token':t,'status':'no_long_shared_boundary'});return 'no_adjacent'
    def measure(track):
        poses,corners=mapcorners.pose_corners(track,cache);last=Polygon(corners[-1]);area=last.area
        adjacent=max(nearby,key=lambda k:last.intersection(nearby[k]).area);frac=last.intersection(nearby[adjacent]).area/area
        if frac<.52:return None
        p=nearby[adjacent];fs=[]
        for c in corners:
            car=Polygon(c);fs.append(car.intersection(p).area/car.area)
        crossed=next((int(k) for k,z in enumerate(fs) if z>.5),None)
        # Lateral side in the initial local vehicle frame, at the closest point on the adjacent lane.
        from shapely.ops import nearest_points
        xy=np.array(nearest_points(start,p)[1].coords[0])-np.array([anchor.x,anchor.y])
        normal=np.array([-np.sin(anchor.heading),np.cos(anchor.heading)])
        return {'lane_id':dm.tokens[adjacent],'side_at_start':'left' if np.dot(xy,normal)>0 else 'right','first_majority_s':.1*crossed,
                'at_1_2_3_4s':[round(fs[k],3) for k in (10,20,30,40)],'final_fraction':float(frac)}
    e=read(WORK3/'evidence'/t/'ready.json');observations=[]
    for name,path,score in opts:
        if name=='original':details=e['trajectories'];text=e['reasoning']
        else:
            q=DATA/'jobs'/path;details=read(q/'scoring.json');text=read(q/'request.json')['proposal']['text']
        rows={k:measure(d) for k,d in details.items()}
        if sum(bool(v) for v in rows.values())>=2:
            observations.append(dict(source=name,path=path,text=text,mean=score,by_seed=rows))
    if not observations:write(dst,{'token':t,'status':'stays_in_lane_or_exits_to_connector'});return 'not_seen'
    references=[]
    for name,z in e['training_references'].items():
        if z['metrics']['score']<.7 or min(z['metrics']['no_at_fault_collisions'],z['metrics']['drivable_area_compliance'])<1:continue
        v=measure({'simulated_poses':z['poses']})
        if v:references.append({'name':name,'score':z['metrics']['score'],'geometry':v})
    write(dst,{'token':t,'status':'observed_crossing','initial_lane':initial_id,'observations':observations,'references':references,
               'evidence_scope':'地图共享边界和实跟车体只用于召回；能否通行、线路方向、箭头/虚实线、前后侧净空和路线仍需从本帧证据核对。'})
    return 'positive'
def main():
    r=read(DATA/'roster.json');a=read(DATA/'accepted-pairs.json');L=read(DATA/'ledger-state.json');rows={}
    for k,v in L['runs'].items():
        t,n=k.split('/')
        if t in a or not v['safe']:continue
        rows.setdefault(t,[]).append((v['mean'],k))
    args=[]
    for t,x in rows.items():
        high=sorted(x,reverse=True)[:3]
        args.append((t,[('original','original',None)]+[('official_text',k,v) for v,k in high]))
    with ProcessPoolExecutor(2) as pool:
        counts=Counter()
        for i,result in enumerate(pool.map(check,args),1):
            counts[result]+=1
            if i%40==0:print(i,counts,flush=True)
    groups={i:[] for i in range(1,9)}
    for p in (DATA/'corridors').glob('*.json'):
        z=read(p)
        if z['status']=='observed_crossing':groups[r[p.stem]['group']].append(p.stem)
    write(DATA/'corridor-index.json',groups);print(counts)
if __name__=='__main__':main()

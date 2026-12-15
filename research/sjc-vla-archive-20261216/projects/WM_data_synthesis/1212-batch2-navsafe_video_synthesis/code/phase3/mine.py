"""Score train-only ego tasks from map matches, real trajectories, and tracked objects."""
from common import *
import numpy as np
import shapely
from geometry import load_log,road_map,read_db,NAV,session
from functools import lru_cache
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import argparse
from itertools import chain

@lru_cache(maxsize=4)
def city_map(name):
    road=road_map(name)
    with read_db(next((NAV/'maps'/name).glob('*/map.gpkg'))) as db:
        signs={str(k):v for k,v in db.execute('select lane_fid,speed_limit_mps from lanes_polygons where speed_limit_mps>0')}
        exits=defaultdict(set)
        for f,t in db.execute('SELECT exit_lane_fid,entry_lane_fid FROM lane_connectors'):
            if f and t:exits[int(t)].add(int(f))
    return road,signs,exits

def lane_features(name,xy,yaw):
    road,signs,exits=city_map(name)
    pts=shapely.points(xy)
    group=np.full(len(pts),-1); lane=group.copy()
    limit=np.zeros(len(group))
    cross=np.zeros(len(group),bool)
    cross[road.connectors_tree.query(pts,predicate='intersects')[0]]=True
    ii,jj=road.lane_tree.query(pts,predicate='intersects')
    if len(ii):
        paths=np.array([road.lane_rows[j].center for j in jj])
        ss=shapely.line_locate_point(paths,pts[ii])
        delta=shapely.get_coordinates(shapely.line_interpolate_point(paths,ss+.3))-shapely.get_coordinates(shapely.line_interpolate_point(paths,np.maximum(0.,ss-.3)))
        align=np.cos(np.arctan2(delta[:,1],delta[:,0])-yaw[ii])
        for i,j in zip(ii[align>.8],jj[align>.8]):
            l=road.lane_rows[j]
            group[i]=int(l.group);lane[i]=int(l.key);limit[i]=signs.get(l.key,0.)
    return group,lane,limit,cross

def extract(job):
    log,rows=job
    path=ROOT/'roles'/f'{log}.jsonl'
    if path.exists():return len(rows)
    frames=load_log(log)
    times=np.array([r['timestamp'] for r in frames])/1e6
    xy=np.array([r['ego2global_translation'][:2] for r in frames])
    w,x,y,z=np.array([r['ego2global_rotation'] for r in frames]).T
    yaw=np.unwrap(np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z)))
    speed=np.array([f['ego_dynamic_state'][0] for f in frames])
    group,lane,limit,cross=lane_features(rows[0]['map'],xy,yaw)
    exits=city_map(rows[0]['map'])[2]
    step=np.linalg.norm(np.diff(xy,axis=0),axis=1)
    norm_t=np.diff(times)
    acc=np.abs(np.diff(speed)/np.maximum(.1,norm_t))
    lat=np.abs(np.diff(yaw)*speed[:-1]/np.maximum(.1,norm_t))
    output=[]
    for row in rows:
        i=row['index'];f=frames[i];j=i+13
        if f['token']!=row['token'] or abs(times[i]*1e6-row['t0_us'])>1:raise ValueError(log)
        if i<4 or j>=len(frames) or step[i:j].sum()<5.0 or min(speed[i:j+1])<-.5:continue
        if max(acc[i:j])>5.0 or max(lat[i:j])>5.0 or not f.get('roadblock_ids'):continue
        v=float(speed[i]); turn=float(np.rad2deg(yaw[j]-yaw[i]))
        theta=yaw[i]
        lateral=float((xy[j]-xy[i])@np.array([-np.sin(theta),np.cos(theta)]))
        anns=f['anns'];boxes=anns['gt_boxes'];names=anns['gt_names']
        cars=boxes[names=='vehicle']
        cx,cy,cr=cars[:,0],cars[:,1],np.cos(cars[:,6])
        front=(cx>4)&(cx<36)&(abs(cy)<2.1)&(cr>.72)
        oncoming=(cx>4)&(cx<55)&(abs(cy)<7.7)&(cr<-.77)
        side=(cx>-15)&(cx<22)&(abs(cy)<5.6)&(abs(cy)>2.)&(cr>.72)
        crossing=(cx>2)&(cx<36)&(abs(cy)<25)&(abs(cr)<.65)
        tags=' '.join(row['tags'])
        junction=bool(cross[i:j+1].any())
        valid=np.flatnonzero(lane[i:j+1]>=0)+i
        changed=bool(len(valid)>1 and group[valid[0]]==group[valid[-1]] and lane[valid[0]]!=lane[valid[-1]])
        merged=bool(len(valid)>1 and group[valid[0]]!=group[valid[-1]] and
                    any(len(exits.get(lane[t],()))>1 and lane[s] in exits[lane[t]]
                        for s,t in zip(valid,valid[1:]) if lane[s]!=lane[t]) and abs(turn)<100)
        signed=limit[i]
        moving=step[i:j].sum()
        closelead=bool(front.any() and min(cx[front])<min(30.,7.+max(v,2.)*2.4))
        slowed=v-min(speed[i+1:j+1])
        vehicles=int(((cx**2+cy**2)<35**2).sum())
        al=float(lat[i:j].max())
        c=[]
        def include(code,ok):
            if ok:c.append(code)
        include('C-2',junction and turn>32 and (row['command']==0 or 'starting_left_turn' in tags) and (crossing.any() or 'unprotected' in tags))
        include('C-5',junction and abs(turn)>24 and (vehicles>=2 or 'crossed_by' in tags))
        include('V-2',junction and ('unprotected' in tags or 'all_way_stop' in tags or 'yield' in tags) and (crossing.any() or oncoming.any()))
        include('V-1',('stop_sign' in tags or 'traffic_light' in tags and (slowed>1.5 or v<1.)) and min(speed[i:j+1])<1.)
        include('V-3',changed and side.any())
        include('V-10',merged and (side.any() or crossing.any() or front.any()))
        include('V-9',junction and front.any() and vehicles>=4 and min(speed[i:j+1])<1.6)
        include('V-7',not front.any() and moving>22 and not changed and (abs(turn)>7 or 'following_lane_without_lead' in tags))
        include('C-10',oncoming.any() and (min(abs(cy[oncoming]))<4.6 or abs(turn)>10))
        include('V-11',oncoming.any() and not changed and abs(turn)<35 and moving>16)
        include('V-4',al>1.5 and abs(turn)>15)
        include('C-9',abs(turn)>25 and moving>15 and not front.any())
        include('C-6','pickup_dropoff' in tags or ('near_barrier_on_driveable' in tags and abs(turn)>9))
        include('V-5',signed>0 and v<=signed+.2 and (v>.83*signed or slowed>2. or any((limit[i:j]>0)&(abs(limit[i:j]-signed)>.8))))
        include('C-3',side.any() and not changed and np.any(abs(cy[side])<3.8))
        include('V-6',closelead and v>2. and speed[j]>.8)
        include('C-1',front.any() and slowed>2.3)
        include('C-4',vehicles>=5 and (crossing.any() or front.any()) and (junction or slowed>2.0))
        include('R-1',('near_pedestrian_on_crosswalk' in tags or 'near_pedestrian_at_pickup_dropoff' in tags or 'waiting_for_pedestrian' in tags) and row['nearby'].get('pedestrian',0))
        include('R-2',np.any((names=='bicycle')&(boxes[:,0]>0)&(boxes[:,0]<25)&(abs(boxes[:,1])<6)))
        include('I-2','near_construction_zone_sign' in tags and row['nearby'].get('traffic_cone',0)>=2)
        include('I-1','near_trafficcone_on_driveable' in tags or 'near_barrier_on_driveable' in tags)
        include('C-8','on_carpark' in tags and v<6. and vehicles>=1)
        if not c and not (junction and abs(turn)>25 or merged or changed):continue
        output.append(dict(row,roles=c,turn_deg=round(turn,3),lateral_m=round(lateral,3),signed_mps=float(signed),
            oncoming=int(oncoming.sum()),front=int(front.sum()),side=int(side.sum()),cross_traffic=int(crossing.sum()),
            active_vehicles=vehicles,merge_task=merged,lane_change=changed,junction=junction,
            peak_lat_acc=round(al,3),peak_acc=round(float(max(acc[i:j])),3),min_speed=round(float(min(speed[i:j+1])),3),
            final_speed=round(float(speed[j]),3),drop_mps=round(float(slowed),3)))
    emit(path,output)
    return len(rows)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--workers',type=int,default=3)
    args=parser.parse_args()
    groups=defaultdict(list)
    for r in source_rows():groups[r['log']].append(r)
    print('LOGS',len(groups),sum(map(len,groups.values())),flush=True)
    jobs=sorted(groups.items(),key=lambda kv:(kv[1][0]['map'],kv[0]))
    with ProcessPoolExecutor(args.workers) as pool:
        for i,n in enumerate(pool.map(extract,jobs,chunksize=3),1):
            if i%100==0:print('LOG',i,flush=True)
    counts=Counter();cities=Counter();origins=Counter();session_set=set()
    for log in groups:
        for r in lines(ROOT/'roles'/f'{log}.jsonl'):
            counts.update(r['roles']);cities[r['map']]+=1;origins[r['origin']]+=1;session_set.add(r['session'])
    save_json(REC/'mining.json',dict(logs=len(groups),scanned=sum(map(len,groups.values())),tagged=sum(cities.values()),
            roles=counts,cities=cities,origin=origins,sessions=len(session_set),note='Overlapping preselection cues, before spacing and validation'))
    print('MINED',counts,flush=True)
if __name__=='__main__':main()

"""Identify actor classes and projected conflicts without assigning unknown objects to VRUs."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor,as_completed
from hashlib import sha256
import pickle
import time
import numpy as np
from source_data import ROOT, SIM_ROOT, read, write, load_candidates, global_planar, local_poses, retry


def inspect(item):
    _, part, child, filename, _, _=item
    binary=retry((SIM_ROOT/"navsim_logs"/part/filename).read_bytes)
    frames=pickle.loads(binary)
    poses=np.array([global_planar(f) for f in frames])
    poses=local_poses(poses,poses[3])
    speed=2*np.linalg.norm(poses[2,:2])
    classes=set()
    measurements=dict(static_gap=60.,cone_gap=60.,vru_gap=60.,traffic_gap=60.,cross_gap=60.,
                      lead_gap=60.,required_decel=0.,cutin_gap=60.,moving_gap=60.,intrusion_gap=60.)
    first={}
    for j, frame in enumerate(frames):
        a=frame["anns"]
        classes.update(a["gt_names"])
        if j<3 or not len(a["gt_names"]):
            continue
        t=(j-3)*.5
        boxes=a["gt_boxes"]
        x,y,yaw=poses[j]
        c,s=np.cos(yaw),np.sin(yaw)
        centers=boxes[:,:2] @ np.array([[c,s],[-s,c]]) + [x,y]
        direction=boxes[:,6]+yaw
        # Axis-aligned bounding extents in the initial ego frame. Used only as a difficulty proxy.
        co,si=np.abs(np.cos(direction)),np.abs(np.sin(direction))
        dx=(co*boxes[:,3]+si*boxes[:,4])/2
        dy=(si*boxes[:,3]+co*boxes[:,4])/2
        rx=centers[:,0]-speed*t
        ry=centers[:,1]
        gx=np.maximum(rx-4,-rx-1.1)-dx
        gy=np.abs(ry)-1.15-dy
        clearance=np.hypot(np.maximum(gx,0),np.maximum(gy,0))
        actual=np.hypot(np.maximum(np.abs(boxes[:,0]-1.45)-2.55-dx,0), np.maximum(np.abs(boxes[:,1])-1.15-dy,0))
        distance=np.minimum(clearance,actual)
        for i in np.flatnonzero((distance<12) | ((t==0)&(rx>0)&(rx<45))):
            name=str(a["gt_names"][i]).lower()
            track=a["track_tokens"][i]
            if t==0:
                first[track]=centers[i]
            if centers[i,0]+dx[i]<0:
                continue
            if name in ("traffic_cone","barrier"):
                measurements["cone_gap"]=min(measurements["cone_gap"],distance[i])
            if name in ("pedestrian","bicycle","bicyclist","cyclist","ped","human","motorcycle"):
                measurements["vru_gap"]=min(measurements["vru_gap"],distance[i])
            if name!="vehicle":
                continue
            measurements["traffic_gap"]=min(measurements["traffic_gap"],distance[i])
            if t==0 and rx[i]>4 and gy[i]<.25:
                vx=float(a["gt_velocity_3d"][i,0])
                gap=max(.25,gx[i])
                measurements["lead_gap"]=min(measurements["lead_gap"],gap)
                closing=max(0,speed-vx)
                measurements["required_decel"]=max(measurements["required_decel"],closing**2/(2*gap))
            if track not in first or t<.5:
                continue
            x0,y0=first[track]
            delta=centers[i]-first[track]
            if np.linalg.norm(delta)<.25*t:
                if t>=2 and x0>3:
                    measurements["static_gap"]=min(measurements["static_gap"],distance[i])
                continue
            if x0>0 and np.linalg.norm(delta)>1:
                measurements["moving_gap"]=min(measurements["moving_gap"],distance[i])
                if abs(y0)>2.1 and abs(ry[i])<2 and abs(y0)-abs(ry[i])>.9 and delta[0]>1:
                    measurements["cutin_gap"]=min(measurements["cutin_gap"],distance[i])
                if abs(delta[1])>1.5 and abs(ry[i])<3 and abs(delta[1])>.4*abs(delta[0]):
                    measurements["cross_gap"]=min(measurements["cross_gap"],distance[i])
                if abs(y0)>2.1 and abs(y0)-abs(ry[i])>.65 and abs(ry[i])<3.8:
                    measurements["intrusion_gap"]=min(measurements["intrusion_gap"],distance[i])
    return dict(child=child,source_sha=sha256(binary).hexdigest(),classes=sorted(map(str,classes)),
                **{k:float(v) for k,v in measurements.items()})


def block(work):
    number,rows=work
    dest=ROOT/"work/actors"/f"{number:05}.json"
    data=[inspect(item) for item in rows]
    write(dest,data)
    return len(rows),Counter(k for row in data for k in row["classes"])


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--workers",type=int,default=1)
    parser.add_argument("--shard",type=int,default=0)
    parser.add_argument("--shards",type=int,default=1)
    parser.add_argument("--smoke",action="store_true")
    args=parser.parse_args()
    rows=load_candidates()
    if args.smoke:
        for item in rows[::39000]:
            print(inspect(item))
    else:
        jobs=[(i,rows[k:k+256]) for i,k in enumerate(range(0,len(rows),256)) if i%args.shards==args.shard]
        start=time.monotonic()
        count=0
        labels=Counter()
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures=[pool.submit(block,job) for job in jobs]
            for f in as_completed(futures):
                n,c=f.result()
                count+=n
                labels.update(c)
                if count%5120==0:
                    print(count,labels,flush=True)
        write(ROOT/"work/actors"/f"progress-{args.shard}.json",dict(completed=count,classes=labels,seconds=time.monotonic()-start))

"""Score native 10-Hz local rear-axle paths against recorded 2-Hz actor boxes."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from data import INPUT, OUTPUT, PACKAGE, can, read, sha, yaw


LENGTH, WIDTH, CENTER_OFFSET = 4.084, 1.85, 1.0


def unit(angle):
    return np.stack([np.cos(angle),np.sin(angle)],axis=-1)


def sideways(axis):
    return np.stack([-axis[...,1],axis[...,0]],axis=-1)


def corners(center, heading, half_l, half_w):
    x=unit(heading)
    y=sideways(x)
    return [center+a*half_l*x+b*half_w*y for a,b in ((1,1),(-1,1),(-1,-1),(1,-1))]


def pack(case, frames):
    prepared=[]
    for frame in frames:
        items=frame["boxes"]
        theta=yaw([r["quaternion_wxyz"] for r in items]) if items else np.empty(0)
        centers=np.asarray([r["center"][:2] for r in items]).reshape(-1,2)
        widths=np.array([r["size_wlh"][0]/2 for r in items])
        lengths=np.array([r["size_wlh"][1]/2 for r in items])
        delta=(frame["timestamp_us"]-case["timestamp_us"])/1e6
        prepared.append((delta,items,centers,theta,lengths,widths))
    clocks=[r[0] for r in prepared]
    if len(clocks)!=8 or np.min(np.diff([0,*clocks]))<.3 or np.max(np.diff([0,*clocks]))>.7 or clocks[-1]>5:
        raise ValueError("Bad annotation clock "+str(clocks))
    return prepared


def ego_pose(case, paths, times):
    paths=np.asarray(paths,dtype=float)
    if paths.ndim!=3 or paths.shape[1:]!=(50,3) or not np.isfinite(paths).all():
        raise ValueError("Expected full native 50 x 3 paths")
    xyh=np.pad(paths,((0,0),(1,0),(0,0)))
    xyh[:,:,2]=np.unwrap(xyh[:,:,2],axis=1)
    grid=np.arange(51)/10
    sampled=np.array([[np.interp(times,grid,curve[:,k]) for k in range(3)] for curve in xyh]).transpose(0,2,1)
    gx,gy,theta=case["ego"]["absolute_rear_axle"]
    c,s=np.cos(theta),np.sin(theta)
    rear=sampled[:,:,:2]@np.array([[c,s],[-s,c]])+[gx,gy]
    heading=sampled[:,:,2]+theta
    return rear+CENTER_OFFSET*unit(heading),heading


def contact(ego,phi,centers,theta,lengths,widths):
    """Broadcast the four separating axes for K ego and N annotated boxes."""
    e=unit(phi)[:,None,:]
    f=unit(theta)[None,:,:]
    de=centers[None,:,:]-ego[:,None,:]
    overlap=np.ones(de.shape[:2],dtype=bool)
    for axis in (e,sideways(e),f,sideways(f)):
        lhs=np.abs((de*axis).sum(axis=-1))
        ego_r=LENGTH/2*np.abs((e*axis).sum(axis=-1))+WIDTH/2*np.abs((sideways(e)*axis).sum(axis=-1))
        other_r=lengths*np.abs((f*axis).sum(axis=-1))+widths*np.abs((sideways(f)*axis).sum(axis=-1))
        overlap &= lhs<=ego_r+other_r+1e-10
    return overlap


def evaluate(case, prepared, paths, check=False):
    ts=[r[0] for r in prepared]
    centers,angles=ego_pose(case,paths,ts)
    hits=[[] for _ in paths]
    comparisons=0
    if check:
        import sys
        sys.path.insert(0,str(PACKAGE/"env/engine-deps"))
        from shapely.geometry import Polygon
    for i,(time,items,other,theta,l,w) in enumerate(prepared):
        collisions=contact(centers[:,i],angles[:,i],other,theta,l,w)
        comparisons += collisions.size
        if check:
            actors=[Polygon(corners(p,h,a,b)) for p,h,a,b in zip(other,theta,l,w)]
            for j in range(len(paths)):
                vehicle=Polygon(corners(centers[j,i],angles[j,i],LENGTH/2,WIDTH/2))
                assert collisions[j].tolist()==[vehicle.intersects(actor) for actor in actors]
        for a,b in zip(*np.nonzero(collisions)):
            obj=items[b]
            hits[a].append({"keyframe":i+1,"time_s":time,"instance":obj["instance_token"],"category":obj["category"]})
    return hits,comparisons


def logged_ego(case, last_evaluation_s):
    p=can(case["scene"],"pose")
    ts=np.array([r["utime"] for r in p])-case["timestamp_us"]
    target=np.arange(1,51)*100000
    last_needed=int(np.ceil(last_evaluation_s*10))*100000
    if ts[0]>0 or ts[-1]<last_needed:
        raise ValueError("Logged comparison lacks support at an evaluated timestamp")
    xy=np.array([r["pos"][:2] for r in p])
    world=np.column_stack([np.interp(target,ts,column) for column in xy.T])
    angle=np.unwrap(yaw([r["orientation"] for r in p]))
    gx,gy,h=case["ego"]["absolute_rear_axle"]
    c,s=np.cos(h),np.sin(h)
    return np.c_[(world-[gx,gy])@np.array([[c,-s],[s,c]]), np.angle(np.exp(1j*(np.interp(target,ts,angle)-h)))]


def forced_overlap(case,prepared):
    """Analytic fixture intercepts one recorded box at every sampled instant."""
    frame=next(r for r in prepared if r[1])
    centre=frame[2][0]
    gx,gy,h=case["ego"]["absolute_rear_axle"]
    c,s=np.cos(h),np.sin(h)
    target=(centre-[gx,gy])@np.array([[c,-s],[s,c]])-[CENTER_OFFSET,0]
    return np.tile([*target,0.0],(50,1))


def write_result(path, result):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")


def main(args):
    visual=INPUT/(args.split+"-visual.json")
    geometry=INPUT/(args.split+"-boxes.json")
    start=perf_counter()
    cases=read(visual)["cases"]
    boxes=read(geometry)["cases"]
    packed={r["token"]:pack(r,boxes[r["token"]]) for r in cases}
    common_elapsed=perf_counter()-start
    output=[]
    for case in cases:
        name=case["token"]
        frames=packed[name]
        if args.smoke:
            paths=[logged_ego(case,frames[-1][0]),forced_overlap(case,frames)]
            ids=["logged_future_CAN","artificial_overlap_fixture"]
        else:
            prediction=read(OUTPUT/(args.split+"-infer")/(name+".json"))
            if prediction.get("manifest_sha256")!=sha(visual):
                raise ValueError("Action manifest differs")
            actions=prediction["actions"]
            if len(actions)!=10 or [r["candidate_index"] for r in actions]!=list(range(10)):
                raise ValueError("Incomplete native candidate menu")
            paths=[r["native_trajectory"] for r in actions]
            ids=[f"{r['branch']}-{r['branch_candidate_index']}" for r in actions]
        t=perf_counter()
        hits,comparisons=evaluate(case,frames,paths)
        elapsed=perf_counter()-t
        if args.smoke:
            reference,_=evaluate(case,frames,paths,check=True)
            assert reference==hits and bool(hits[1])
        output.append({"token":name,"scene":case["scene"],"log":case["recording"],"ids":ids,
                       "actor_count_by_frame":[len(f[1]) for f in frames],"keyframe_time_s":[f[0] for f in frames],
                       "geometry_predicates":comparisons,"runtime_s":elapsed,
                       "collision":[bool(h) for h in hits],"actor_collisions":hits,
                       "moving_category_collision":[any(z["category"].startswith(("vehicle.","human.pedestrian."))
                                                           for z in h) for h in hits]})
    result={"split":args.split,"input_sha256":sha(visual),"boxes_sha256":sha(geometry),
            "dataset":"log replay; native actor annotation BEV rectangles at actual 2Hz keyframes",
            "purpose":"CPU fixture and recorded ego" if args.smoke else "frozen native candidate menu",
            "common_io_and_packing_s":common_elapsed,"external_simulator_queries":0,"cases":output}
    write_result(OUTPUT/(args.split+("-geometry-smoke.json" if args.smoke else "-native-scores.json")),result)
    print("geometry",len(output),"cases,",sum(row["geometry_predicates"] for row in output),"rectangle pairs")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--split",choices=("development","confirmation"),default="development")
    p.add_argument("--smoke",action="store_true")
    main(p.parse_args())

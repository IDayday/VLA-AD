"""Score each PDM demonstration against its own four-second observation and map."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import sha256
import json
import lzma
import multiprocessing
import os
import pickle
import sys
import time
import traceback
from pathlib import Path

from source_data import (ROOT, TASK, SCORING, RECOG, SIM_ROOT, load_candidates, digest,
                         read, write, retry, linked, global_planar, local_poses, trace_features)
import numpy as np

sys.path.insert(0, str(TASK.parent / "1121-first-baselines/code/navsim_r2"))
from score import runtime

runtime(1)
os.environ["NAVSIM_EXP_ROOT"] = str(ROOT / "work")
sys.path[:0] = [str(SCORING), str(RECOG / "1016-rl_representation_analysis/code/upstream")]
import shapely
from observed_scoring import score_trajectory
from navsim.common.dataclasses import Trajectory
from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling

SAMPLING = TrajectorySampling(num_poses=8, interval_length=0.5)
CACHE = SCORING / "cache/metrics_4s"
PROTOCOL = dict(name="simscale_observed_4s_pdms_v1", observation_seconds=4, trajectory_seconds=4,
                ttc_evaluation_seconds=3.1, ttc_lookahead_seconds=[0, .3, .6, .9],
                benchmark_equivalent=False, padding=False, extrapolation=False)
IDENTITY = dict(protocol=PROTOCOL, scoring=read(SCORING/"configs/simscale.json")["baseline"]["scoring"],
                processor=digest(SCORING/"observed_processor.py"), scorer=digest(SCORING/"observed_scoring.py"))
BLOCK = 128


def cached_observation(partition, stem, raw_sha, current):
    directory = CACHE / partition / stem
    meta = read(directory / "complete.json")
    signature = json.dumps(dict(source=raw_sha, **IDENTITY), sort_keys=True, separators=(",", ":"))
    if sha256(signature.encode()).hexdigest() != meta["identity"]:
        raise ValueError("metric cache input checksum or protocol mismatch")
    path = directory / stem / "unknown" / current["token"] / "metric_cache.pkl"
    if Path(meta["path"]).parts[-5:] != path.parts[-5:]:
        raise ValueError("cache token mismatch")
    binary = retry(path.read_bytes)
    if sha256(binary).hexdigest() != meta["sha256"]:
        raise ValueError("cache checksum mismatch")
    cache = pickle.loads(lzma.decompress(binary))
    if (len(cache.observation._occupancy_maps) != 41 or cache.ego_state.time_us != current["timestamp"]
            or not np.allclose(cache.ego_state.rear_axle.array[:2], current["ego2global_translation"][:2],
                               rtol=0, atol=0.001)):
        raise ValueError("cache position, time or coverage mismatch")
    return cache, meta["sha256"]


def route_features(cache, global_path, speed, last_turn):
    # Signed lateral distance and heading are relative to the routed map centerline.
    path = cache.centerline.linestring
    selected = global_path[[3, 5, 7, 9, 11]]
    with np.errstate(invalid="ignore"):
        arclength = shapely.line_locate_point(path, shapely.points(selected[:, :2]))
        offsets = np.stack([np.maximum(0, arclength-.65), arclength, arclength+.65])
        xy = shapely.get_coordinates(shapely.line_interpolate_point(path, offsets.flatten())).reshape(3, 5, 2)
    tangent = xy[2]-xy[0]
    heading = np.arctan2(tangent[:, 1], tangent[:, 0])
    error = selected[:, 2]-heading
    err = np.rad2deg(np.arctan2(np.sin(error), np.cos(error)))
    delta = selected[:, :2]-xy[1]
    lat = -delta[:, 0]*np.sin(heading) + delta[:, 1]*np.cos(heading)
    result = dict(route_turn=float(np.ptp(np.rad2deg(np.unwrap(heading)))),
                  route_progress=arclength[-1]-arclength[0], route_length=path.length,
                  at_endpoint=bool(arclength[-1] >= path.length-.05))
    for i in range(5):
        result[f"lat{i}"] = lat[i]
        result[f"yaw{i}"] = err[i]

    # Hold the current speed and yaw rate for up to 3s, then test the front corners.
    ts = np.arange(0, 3.01, .25)
    omega = np.deg2rad(last_turn)*2
    start = selected[0]
    theta = start[2] + omega*ts
    ahead = ts*speed*np.sinc(omega*ts/(2*np.pi))
    xy = start[:2]+ahead[:,None]*np.column_stack([np.cos(theta-omega*ts/2), np.sin(theta-omega*ts/2)])
    forward = np.column_stack([np.cos(theta),np.sin(theta)])
    normal = np.column_stack([-np.sin(theta),np.cos(theta)])
    car = cache.ego_state.car_footprint.vehicle_parameters
    front = xy + car.front_length*forward
    half_width = car.width / 2
    test = np.vstack([front + half_width*normal, front - half_width*normal])
    # Sample left and right distance from ego center to the first gap in drivable coverage.
    rays = np.arange(.25, 6.01, .25)
    f = np.column_stack([np.cos(selected[:,2]), np.sin(selected[:,2])])
    n = np.column_stack([-f[:,1], f[:,0]])
    origins = selected[:,:2]+car.rear_axle_to_center*f
    samples = origins[:,None,:] + np.r_[rays,-rays][None,:,None]*n[:,None,:]
    pts = np.vstack([test, samples.reshape(-1,2),origins])
    area = cache.drivable_area_map
    indices, polygons = area._str_tree.query(shapely.points(pts), predicate="within")
    layers = np.array([item.name for item in area._map_types])[polygons]
    within = np.zeros(len(pts),dtype=bool)
    within[indices[np.isin(layers, ["ROADBLOCK","INTERSECTION","DRIVABLE_AREA","CARPARK_AREA"])]]=True
    result["junction"] = bool(np.any((layers=="INTERSECTION") & (indices >= len(pts)-5)))
    out = ~within[:len(test)].reshape(2,-1).all(0)
    result["exit_time"] = float(ts[out][0] if out.any() else 4)
    rights = within[len(test):-5].reshape(5,2,-1)
    margins = np.cumprod(rights,axis=2).sum(2)*.25-half_width
    for i in range(5):
        result[f"margin{i}"]=margins[i].min()
    result.update(left=margins[0,0],right=margins[0,1])
    return result


def interactions(frames, poses, speed):
    # All actor coordinates below use the perturbed ego frame, never a parent log replay.
    closest = dict(vru=80., moving=80., crossing=80., lead=80., lateral=80., ttc=9.,
                   required_brake=0., cutin=80., actors=0, vru_present=False)
    initial = {}
    for j, frame in enumerate(frames[3:12]):
        ann = frame["anns"]
        boxes = np.asarray(ann["gt_boxes"])
        if len(boxes)==0:
            continue
        pose=poses[3+j]
        c, s = np.cos(pose[2]),np.sin(pose[2])
        centers=boxes[:,:2] @ np.array([[c,s],[-s,c]]) + pose[:2]
        # Distance to simulated ego and to constant-speed straight continuation.
        radii=np.minimum(2.6,np.hypot(boxes[:,3],boxes[:,4])/2)
        gap=np.linalg.norm(centers-[1.5+speed*.5*j,0.],axis=1)-radii-1.05
        along=np.linalg.norm(boxes[:,:2]-[1.5,0.],axis=1)-radii-1.05
        dist=np.minimum(gap,along)
        if gap.min()<.8:
            closest["ttc"]=min(closest["ttc"],.5*j)
        if j==0:
            closest["actors"]=int((dist<20).sum())
            for i,t in enumerate(ann["track_tokens"]):
                initial[t]=centers[i]
                if boxes[i,0]>0 and abs(boxes[i,1])<2:
                    clearance=max(.1,boxes[i,0]-3.9-radii[i])
                    closest["lead"]=min(closest["lead"],clearance)
                    closing=max(0,speed-float(ann["gt_velocity_3d"][i,0]))
                    closest["required_brake"]=max(closest["required_brake"],closing**2/(2*clearance))
        for i in np.flatnonzero(dist<16):
            name=str(ann["gt_names"][i]).lower()
            if name in ("pedestrian","bicycle","bicyclist","cyclist","ped","human","motorcycle"):
                closest["vru_present"]=True
                closest["vru"]=min(closest["vru"],dist[i])
            token=ann["track_tokens"][i]
            if token not in initial:
                continue
            x,y=initial[token]
            displacement=centers[i]-initial[token]
            if np.linalg.norm(displacement)>1.0:
                closest["moving"]=min(closest["moving"],dist[i])
                if abs(displacement[1])>1.2 and x>0 and abs(centers[i,1])<3.0:
                    closest["crossing"]=min(closest["crossing"],dist[i])
                if abs(y)>2.0 and x>0 and abs(centers[i,1])<1.8 and displacement[0]>1:
                    closest["cutin"]=min(closest["cutin"],dist[i])
                if abs(boxes[i,1])>1.8 and abs(boxes[i,0])<6:
                    closest["lateral"]=min(closest["lateral"],dist[i])
    return closest


def measure(row):
    _, part, child, filename, log, end=row
    path=SIM_ROOT / "navsim_logs" / part / filename
    raw=retry(path.read_bytes)
    raw_sha=sha256(raw).hexdigest()
    frames=pickle.loads(raw)
    current=frames[3]
    if (current["log_token"]!=child or current["log_name"]!=path.stem or end!=11
            or not all(linked(a,b) for a,b in zip(frames[:11],frames[1:12]))):
        raise ValueError("identity or continuity")
    global_path=np.asarray([global_planar(f) for f in frames[:12]])
    poses=local_poses(global_path,global_path[3])
    cache,cache_sha=cached_observation(part,path.stem,raw_sha,current)
    score=score_trajectory(cache,Trajectory(poses[4:12],SAMPLING))
    features=trace_features(poses)
    features.update(route_features(cache,global_path,features["speed"],features["history_turn"]))
    features.update(interactions(frames,poses,features["speed"]))
    features.update(score)
    features.update(cmd=int(np.argmax(current["driving_command"])),
                    signal=any(red and str(lane) in cache.route_lane_ids for lane,red in current["traffic_lights"]),
                    start_token=current["token"], cache_sha=cache_sha, source_sha=raw_sha,
                    fingerprint=sha256(global_path.tobytes()+str(current["timestamp"]).encode()).hexdigest())
    result={k:(v.item() if isinstance(v,np.generic) else v) for k,v in features.items()}
    if not all(np.isfinite(v) for v in result.values() if isinstance(v,float)):
        raise ValueError("nonfinite")
    return result


def process_block(work):
    number, items, directory = work
    path=directory/f"{number:05}.json"
    if path.exists():
        previous=read(path)
        if [r["child"] for r in previous]==[r[2] for r in items] and all("error" not in r for r in previous):
            return number,len(items),0
    results=[]
    errors=0
    for row in items:
        try:
            values=measure(row)
        except Exception as exc:
            errors+=1
            values=dict(error=type(exc).__name__,detail=str(exc)[:300],trace=traceback.format_exc()[-720:])
        results.append(dict(child=row[2],**values))
    write(path,results)
    return number,len(items),errors


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--workers",type=int,default=1)
    parser.add_argument("--shards",type=int,default=1)
    parser.add_argument("--shard",type=int,default=0)
    parser.add_argument("--smoke",type=int,default=0)
    parser.add_argument("--out",default="teacher")
    args=parser.parse_args()
    rows=load_candidates()
    out=ROOT/"work"/args.out
    out.mkdir(parents=True,exist_ok=True)
    start=time.monotonic()
    if args.smoke:
        rows=[rows[i] for i in np.linspace(0,len(rows)-1,args.smoke,dtype=int)]
        for row in rows:
            result=measure(row)
            print(row[2],result["score"],result["lat0"],result["exit_time"],flush=True)
        print("smoke",len(rows),time.monotonic()-start)
        return
    work=[(i,rows[j:j+BLOCK],out) for i,j in enumerate(range(0,len(rows),BLOCK)) if i%args.shards==args.shard]
    status=out/f"progress-{args.shard}.json"
    count=errors=0
    with ProcessPoolExecutor(max_workers=args.workers,mp_context=multiprocessing.get_context("fork")) as pool:
        futures=[pool.submit(process_block,job) for job in work]
        for i,future in enumerate(as_completed(futures),1):
            block,done,bad=future.result()
            count+=done
            errors+=bad
            if i<4 or i%10==0 or i==len(work):
                report=dict(completed=count,expected=sum(len(w[1]) for w in work),errors=errors,
                            seconds=time.monotonic()-start,node=os.uname().nodename,blocks=i,
                            code=digest(Path(__file__)),time=time.time())
                write(status,report)
                print(report,flush=True)
                if count>=256 and errors>count*.1:
                    raise RuntimeError(f"Systemic errors in block {block}")
    if errors:
        raise RuntimeError(f"{errors} rows need repair")


if __name__=="__main__":
    main()

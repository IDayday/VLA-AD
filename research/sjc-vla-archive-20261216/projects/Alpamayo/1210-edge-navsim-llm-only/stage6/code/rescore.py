"""Four-second v2.2 teacher diagnostics from the synthetic history, maps and log replay."""
import argparse
import gc
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import sha256
import multiprocessing
from pathlib import Path
import pickle
import traceback
from source_data import retry, global_planar, local_poses, linked
from v2_inputs import V, BOUND, INPUT
from source_data import ROOT, TASK, SIM_ROOT, frames_at, load_candidates, read, write, digest
import sys,os,time,numpy as np
sys.path.insert(0,str(TASK.parent/'1121-first-baselines/code/navsim_r2'))
from score import runtime, scoring
runtime(2)
os.environ["NAVSIM_EXP_ROOT"]=str(ROOT/'v2/work')
from navsim.common.dataclasses import Scene, SensorConfig, Trajectory
from navsim.common.enums import SceneFrameType
from navsim.planning.scenario_builder.navsim_scenario import NavSimScenario
from navsim.planning.metric_caching.metric_cache_processor import MetricCacheProcessor
from navsim.evaluate.pdm_score import pdm_score
from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
sampling,sim,scorer,traffic=scoring(2)
import shapely
from navsim.planning.simulation.planner.pdm_planner.scoring.pdm_scorer import (
    ego_is_comfortable, ego_states_to_state_array, TimePoint, SemanticMapLayer, BBCoordsIndex)

BLOCK=40
COLS="no_at_fault_collisions drivable_area_compliance driving_direction_compliance traffic_light_compliance ego_progress time_to_collision_within_bound lane_keeping history_comfort pdm_score".split()
KEYS="nc2 dac2 ddc2 tlc ep2 ttc2 lk hc score2".split()


class Processor(MetricCacheProcessor):
    def _load_route_dicts(self, scenario, route_roadblock_ids):
        blocks,lanes=super()._load_route_dicts(scenario, route_roadblock_ids)
        self.lanes=lanes
        return blocks,lanes


def comfort_bits(array):
    good=ego_is_comfortable(array[None],np.arange(len(array),dtype=float)*.1)[0]
    return int((~good).astype(int) @ (1<<np.arange(len(good))))


def diagnose(cache,states,values,raw,lanes,lights):
    past=cache.past_human_trajectory
    assert past.duration_us==1500000 and past.end_time.time_us==raw[3]["timestamp"]
    assert len(past.get_sampled_trajectory())==4 and scorer._human_past_trajectory is past
    times=[TimePoint(past.start_time.time_us+i*100000) for i in range(16)]
    history=ego_states_to_state_array(past.get_state_at_times(times))
    assert np.isfinite(history).all() and np.isfinite(states).all() and states.shape==(41,11)
    # Reproduce the exact history slice used by the pinned NAVSIM scorer.
    bits=comfort_bits(np.concatenate([history[:-2],states]))
    assert (bits==0)==bool(values["hc"])
    values.update(hc_flags=bits,hist_flags=comfort_bits(history),future_flags=comfort_bits(states))

    pts=shapely.points(scorer._ego_coords[1,:,BBCoordsIndex.CENTER])
    distances=shapely.distance(pts,cache.centerline.linestring)
    area=cache.drivable_area_map
    ii,jj=area._str_tree.query(pts,predicate="within")
    junction=np.zeros(41,dtype=bool)
    for i,j in zip(ii,jj):
        if area._map_types[j]==SemanticMapLayer.INTERSECTION:
            junction[i]=True
    n=peak=0
    for distance in distances[~junction]:
        n=n+1 if distance>.5 else 0
        peak=max(peak,n)
    assert bool(values["lk"])==(peak<20) and np.isfinite(distances).all()
    values.update(lk_run=peak,lk_junctions=int(junction.sum()),lk_tail_junctions=int(junction[-11:].sum()),
                  lk_first_junction=int(junction[0]),lk_peak=float(distances.max()),
                  lk_tail_max=float(distances[-11:].max()),lk_tail_mean=float(distances[-11:].mean()),
                  lk_tail_range=float(np.ptp(distances[-11:])),
                  **{"lk_d"+str(i):float(distances[i]) for i in range(0,41,5)})

    # Reconstruct raw on-route statuses before the planner's route correction.
    assert len(lights)==41
    signal=[{str(k):v for k,v in f["traffic_lights"]} for f in raw[3:12]]
    assert all(len(s)==len(f["traffic_lights"]) and all(isinstance(v,(bool,np.bool_)) for v in s.values())
               for s,f in zip(signal,raw[3:12]))
    onroute=[set(s).intersection(lanes) for s in signal]
    red=[{"red_light_"+k for k in r if s[k]} for s,r in zip(signal,onroute)]
    violations=active=missing=controlled=0
    for t,(tokens,geos) in enumerate(lights):
        assert set(tokens)==red[t//5] and len(geos)==len(tokens)
        if tokens:
            assert set(tokens).issubset(scorer._observation[t].tokens)
            active+=1
            violations+=int(shapely.intersects(geos,scorer._ego_polygons[1,t]).any())
    assert bool(values["tlc"])==(violations==0)
    # Check for a signal-controlled route connector reached without a recorded status.
    actor=scorer._ego_polygons[1]
    hull=shapely.envelope(shapely.multipoints(scorer._ego_coords[1,:,:4].reshape(-1,2)))
    for k,lane in lanes.items():
        if "Connector" not in type(lane).__name__ or not lane.has_traffic_lights():
            continue
        if not shapely.intersects(hull,lane.polygon):
            continue
        touches=np.flatnonzero(shapely.intersects(actor,lane.polygon))
        controlled+=len(touches)
        missing+=sum(k not in signal[t//5] for t in touches)
    values.update(tl_frames=sum(bool(s) for s in signal),tl_route=sum(bool(s) for s in onroute),
                  tl_red=active,tl_hits=violations,tl_controlled=controlled,tl_unknown=missing)
    return values


def measure(item):
    row,h=item
    _,part,child,filename,log,end=row
    path=SIM_ROOT/"navsim_logs"/part/filename
    blob=retry(path.read_bytes)
    assert sha256(blob).hexdigest()==h
    raw=pickle.loads(blob)[:12]
    assert raw[3]["log_token"]==child and raw[3]["log_name"]==path.stem and end==11
    assert len(raw)==12 and all(linked(a,b) for a,b in zip(raw,raw[1:]))
    assert all("traffic_lights" in f and f["traffic_lights"] is not None for f in raw)
    for f in raw:
        f["lidar_path"]=f["lidar_path"] or ""
    scene=Scene.from_scene_dict_list(raw,SIM_ROOT/"sensor_blobs"/part,4,8,SensorConfig.build_no_sensors())
    scenario=NavSimScenario(scene,os.environ["NUPLAN_MAPS_ROOT"],os.environ["NUPLAN_MAP_VERSION"])
    proc=Processor(None,True,sampling)
    cache=proc.compute_metric_cache(scenario)
    # SimScale uses longer child IDs than the native heuristic. No human penalty filter.
    cache.scene_type=SceneFrameType.SYNTHETIC
    cache.human_trajectory=None
    lights=cache.observation._occupancy_maps_tl
    path=np.array([global_planar(f) for f in raw])
    poses=local_poses(path,path[3])[4:]
    traj=scene.get_future_trajectory()
    assert np.allclose(poses[:,:2],traj.poses[:,:2],atol=1e-4,rtol=0)
    assert np.max(abs(np.exp(1j*poses[:,2])-np.exp(1j*traj.poses[:,2])))<1e-5
    result,states=pdm_score(cache,Trajectory(poses,TrajectorySampling(num_poses=8,interval_length=.5)),sampling,sim,scorer,traffic)
    values={k:float(result.at[0,c]) for k,c in zip(KEYS,COLS)}
    assert all(0<=v<=1 for v in values.values())
    nc,dac,ddc,tlc,ep,ttc,lk,hc,total=values.values()
    assert abs(total-nc*dac*ddc*tlc*(5*ep+5*ttc+2*lk+2*hc)/14)<1e-10
    return diagnose(cache,states,values,raw,proc.lanes,lights)


def process_block(work):
    number, items, directory = work
    path=directory/f"{number:05}.json"
    if path.exists():
        previous=read(path)
        if [r["child"] for r in previous]==[r[0][2] for r in items] and all("error" not in r for r in previous):
            return number,len(items),0
    results=[]
    errors=0
    for row in items:
        try:
            values=measure(row)
        except Exception as exc:
            errors+=1
            values=dict(error=type(exc).__name__,detail=str(exc)[:300],trace=traceback.format_exc()[-720:])
        results.append(dict(child=row[0][2],**values))
    write(path,results)
    return number,len(items),errors


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--workers",type=int,default=1)
    parser.add_argument("--shards",type=int,default=1)
    parser.add_argument("--shard",type=int,default=0)
    parser.add_argument("--smoke",type=int,default=0)
    parser.add_argument("--out",default="scores")
    args=parser.parse_args()
    assert digest(INPUT)==read(BOUND)["sha"]
    rows=read(INPUT)
    out=V/"work"/args.out
    out.mkdir(parents=True,exist_ok=True)
    start=time.monotonic()
    if args.smoke:
        rows=[rows[i] for i in np.linspace(0,len(rows)-1,args.smoke,dtype=int)]
        for row in rows:
            result=measure(row)
            print(row[0][2],result,flush=True)
        print("smoke",len(rows),time.monotonic()-start)
        return
    # Preload the four maps before fork. Skip scanning immutable imports in planner GC.
    for idx in (0,1,2,5):
        print("warm",idx,measure(rows[idx]),flush=True)
    gc.collect()
    gc.freeze()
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

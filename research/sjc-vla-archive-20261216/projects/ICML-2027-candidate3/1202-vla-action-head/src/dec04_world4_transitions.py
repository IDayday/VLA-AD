"""Explain frozen World4Scorer replay mismatches by controlled tracker substitutions."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import hashlib
import multiprocessing as mp
from pathlib import Path
import sys

import numpy as np
from credit_inertia_formal_data import frame_window,population
from pack_labels import atomic_json
from residual_panel import ROOT,read,sha
from tracking_geometry import activate_runtime
from world4scorer_public_control import Rollout,risk
from world4scorer_public_mechanism import FEATURES, transition

DEST=ROOT/"evidence/resume-1204/transition-mismatch"
DATA=ROOT/"cache/world4scorer-public/full"
MODES=("native","no-reference","translated","rotated","observed-pose","observed-motion","local")
G={}


def at_pose(original, pose):
    from nuplan.common.actor_state.ego_state import EgoState
    from nuplan.common.actor_state.state_representation import StateSE2
    d=original.dynamic_car_state
    return EgoState.build_from_rear_axle(StateSE2(*pose),d.rear_axle_velocity_2d,d.rear_axle_acceleration_2d,
                original.tire_steering_angle,original.time_point,original.car_footprint.vehicle_parameters,
                is_in_auto_mode=original.is_in_auto_mode,angular_vel=d.angular_velocity,angular_accel=d.angular_acceleration,
                tire_steering_rate=d.tire_steering_rate)


def thresholds(a,b):
    from navsim.planning.simulation.planner.pdm_planner.scoring import pdm_comfort_metrics as ec
    ticks=np.arange(36)*.1
    old=ec.extract_features(a[:,5:],ticks)
    new=ec.extract_features(b[:,:-5],ticks)
    vals=[]
    for key in FEATURES:
        diff=new[key][None,:,:]-old[key][:,None,:]
        vals.append(ec.calculate_rms(diff.reshape(-1,36)).reshape(64,64)/getattr(ec,key+"_threshold"))
    return np.stack(vals)


@lru_cache(maxsize=32)
def cached(token):
    from score import load_cache,verify_cache_identity
    log,path=G["paths"][token]
    c=load_cache(path)
    verify_cache_identity(c,"v2.2",log,token)
    return c


def init():
    G["rollout"]=Rollout()


def inspect(aidx):
    from navsim.common.dataclasses import EgoStatus
    from navsim.planning.scenario_builder.navsim_scenario_utils import ego_status_to_ego_state
    from nuplan.common.actor_state.state_representation import TimePoint
    from nuplan.common.actor_state.vehicle_parameters import get_pacifica_parameters

    z=G["audit"]
    token=z["token"][aidx]
    idx=G["index"][token]
    _,frames=frame_window(G["rows"][token])
    caches=[cached(f["token"]) for f in frames]
    local=G["local"][idx];menus=G["proposals"][idx];base=G["base"][idx]
    engine=G["rollout"]
    poses=np.array([[c.ego_state.rear_axle.x,c.ego_state.rear_axle.y,c.ego_state.rear_axle.heading] for c in caches])
    centered=poses.copy();centered[:,:2]-=poses[-1,:2]
    native_yaw=poses[-1,2]
    c,s=np.cos(native_yaw),np.sin(native_yaw)
    rotated=centered.copy()
    rotated[:,:2]=centered[:,:2]@np.array([[c,-s],[s,c]])
    rotated[:,2]=np.arctan2(np.sin(poses[:,2]-native_yaw),np.cos(poses[:,2]-native_yaw))
    by_mode={m:[] for m in MODES}
    for k,cache in enumerate(caches):
        ego=cache.ego_state
        e=EgoStatus(local[k,:3].astype(float),local[k,3:5],local[k,5:7],local[k,7:11],True)
        obs=ego_status_to_ego_state(e,get_pacifica_parameters(),ego.time_point)
        final=ego_status_to_ego_state(e,get_pacifica_parameters(),TimePoint(k*500_000))
        conditions=(ego,ego,at_pose(ego,centered[k]),at_pose(ego,rotated[k]),at_pose(ego,local[k,:3]),obs,final)
        for name,state in zip(MODES,conditions,strict=True):
            reference=cache.trajectory if name=="native" else None
            by_mode[name].append(engine.commands(state,menus[k],reference))
    counts=np.zeros((len(MODES),3),int); incremental=counts.copy()
    maps=counts.copy();features=np.zeros(4,int); flipped_margin=[]
    for k in range(3):
        vals=[thresholds(by_mode[m][k],by_mode[m][k+1]) for m in MODES]
        mask=[(v<=1).all(0) for v in vals]
        f=[transition(base[k+1],m) for m in mask]
        np.testing.assert_array_equal(f[0],z["native_F"][aidx,k])
        np.testing.assert_array_equal(f[-1],z["local_F"][aidx,k])
        diff=mask[0]!=mask[-1]
        if diff.sum()!=z["ec_mismatch"][aidx,k]:
            raise ValueError("Threshold substitution failed to reproduce the archived end points")
        for j in range(len(MODES)):
            counts[j,k]=(mask[j]!=mask[0]).sum()
            maps[j,k]=(f[j]!=f[0]).sum()
            incremental[j,k]=(mask[j]!=mask[max(j-1,0)]).sum()
        altered=((vals[0]<=1)!=(vals[-1]<=1))&diff[None,:,:]
        features+=altered.sum((1,2))
        flipped_margin.extend(np.abs(vals[0][altered]-1).tolist())
    return {"token":str(token),"mismatch":bool(z["ec_mismatch"][aidx].any()),
            "bits_vs_native":counts.sum(1).tolist(),"incremental_bit_changes":incremental.sum(1).tolist(),
            "decisions_vs_native":maps.sum(1).tolist(),"threshold_flips_by_feature":features.tolist(),
            "native_fraction_to_threshold":flipped_margin}


def run(fixture,workers):
    DEST.mkdir(parents=True,exist_ok=True)
    activate_runtime("v2.2",DEST/"runtime")
    sys.path.insert(0,str(ROOT/"src/native"))
    import score
    manifest=DATA/"mechanism/PASS.json"
    release=ROOT/"evidence/world4scorer-public/mechanism-full.json"
    if read(manifest)["report_sha256"]!=sha(release):
        raise ValueError("Original mechanism release hash differs")
    proof=read(release)
    audit_arr=DATA/"mechanism/audited-chains.npz"
    requests=DATA/"requests.npz"
    route=DATA/"predictions/routing.npz"
    if proof["audit_sha256"]!=sha(audit_arr) or proof["request_source_sha256"]!=sha(requests) or proof["official_five_arm_routing_sha256"]!=sha(route):
        raise ValueError("Frozen source hashes changed")
    with np.load(audit_arr,allow_pickle=False) as z:
        G["audit"]={k:z[k] for k in ("token","native_F","local_F","ec_mismatch","suffix_physical_sync","suffix_seed_matches_online_physical")}
    with np.load(requests,allow_pickle=False) as z:
        for k in ("local","base","proposals","token"): G[k]=z[k]
    G["index"]={t:i for i,t in enumerate(G["token"])}
    G["rows"]={r["token"]:r for r in population("TEST")}
    G["paths"],_,_=score.population("TEST","v2.2")
    audit=G["audit"]
    diff=audit["ec_mismatch"].any(1)
    ids=np.flatnonzero(diff).tolist()
    control=sorted(np.flatnonzero(~diff).tolist(),key=lambda i:hashlib.sha256(audit["token"][i].encode()).hexdigest())[:len(ids)]
    if len(ids)!=176:
        raise ValueError("Original mismatch stratum differs")
    actual=ids[:1]+control[:1] if fixture else ids+control
    if workers==1:
        init();results=list(map(inspect,actual))
    else:
        with ProcessPoolExecutor(max_workers=workers,mp_context=mp.get_context("fork"),initializer=init) as pool:
            results=list(pool.map(inspect,actual,chunksize=2))
    sorted_scores=np.sort(G["base"][:,3].astype(float),axis=1)
    margin=sorted_scores[:,-1]-sorted_scores[:,-2]>np.log(100.)
    with np.load(route,allow_pickle=False) as z:
        np.testing.assert_array_equal(z["token"],G["token"])
        route_idx={n:i for i,n in enumerate(z["names"])}
        acts=z["action_id"][margin]
        if not (acts==acts[:,[route_idx["base"]]]).all():
            raise ValueError("A margin-certified action changed across history protocols")
    out={"status":"PASS","fixture":fixture,"rows":len(results),"modes":MODES,"features":FEATURES,
         "sources":{str(p.relative_to(ROOT)):sha(p) for p in (audit_arr,requests,route,ROOT/"notes/world4-transition-audit-dec04.md")},
         "margin_certified":int(margin.sum()),"margin_total":len(margin),"strata":{},"records":results}
    for name,flag in (("discrepant",True),("matched",False)):
        selected=[r for r in results if r["mismatch"]==flag]
        distances=[v for r in selected for v in r["native_fraction_to_threshold"]]
        out["strata"][name]={"rows":len(selected),**{k:np.asarray([r[k] for r in selected]).sum(0).tolist()
              for k in ("bits_vs_native","incremental_bit_changes","decisions_vs_native","threshold_flips_by_feature")},
             "native_margin_percent_median_max":(100*np.array([np.median(distances),max(distances)])).tolist() if distances else []}
    target=DEST/("fixture.json" if fixture else "full.json")
    atomic_json(target,out)
    print(out["strata"],out["margin_certified"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--fixture",action="store_true")
    p.add_argument("--workers",type=int,default=1)
    a=p.parse_args()
    run(a.fixture,a.workers)

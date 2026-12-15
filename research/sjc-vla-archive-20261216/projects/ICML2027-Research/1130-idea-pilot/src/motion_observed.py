"""Assemble single-world perception and VLA inputs for response and history-acquisition models."""

from functools import lru_cache
import json
import os
from pathlib import Path

import numpy as np

from feedback_data import TASK
from world_action_menu import ego_at, longitudinal_menu
from world_pair_physics import library

ROOT=TASK/"inputs/world-motion"
RESULT=TASK/"results/world-motion"
WORLDS=("slow","fast")


def read(path):
    return json.loads(Path(path).read_text())


@lru_cache(maxsize=4)
def source_pca():
    with np.load(TASK/"results/visual-context/pca.npz") as f:
        return f["mean"],f["components"][:24]


def project_vla(vector):
    mean,basis=source_pca()
    return (vector.astype(float)-mean) @ basis.T


def plan_summary(row):
    p=np.asarray(row["native_trajectory"],dtype=float)
    xy=np.vstack((np.zeros((1,2)),p[:40,:2]))
    speed=np.linalg.norm(np.diff(xy,axis=0),axis=1)*10
    return np.r_[p[[4,9,19,29,39],:2].ravel(),speed[:10].mean(),speed[-10:].mean(),speed.mean(),
                 np.linalg.norm(np.diff(xy,axis=0),axis=1).sum()]


def vla_observation(folder):
    history,static=folder/"ACTIONS.json",folder/"REPEATED_CURRENT.json"
    if not history.exists() or not static.exists():
        return None
    def gather(receipt_path,vector_path):
        receipt=read(receipt_path)
        with np.load(vector_path) as vec:
            names=vec["world"].tolist()
            hidden=vec["h_post_block_float32"]
        out={}
        for j,name in enumerate(names):
            raw=[row for row in receipt["actions"] if row["world"]==name and row["head"]=="rl"]
            if not raw:
                raise ValueError(f"No RL predictions for {name} at {receipt_path}")
            trajectory=np.mean([plan_summary(row) for row in raw],axis=0)
            out[name]=(np.r_[trajectory,project_vla(hidden[j])],float(trajectory[-1]))
        return out
    h=gather(history,folder/"VLM.npz")
    s=gather(static,folder/"VLM_REPEATED_CURRENT.npz")
    if len(s)!=1 or set(h)!=set(WORLDS):
        raise ValueError(f"Unexpected history/static grouping at {folder}")
    return next(iter(s.values())),[h[w] for w in WORLDS]


def tracker_observation(case_id,lightweight=False):
    base="world-ssdlite" if lightweight else "world-rgb-tracker"
    p=TASK/"results"/base/"motion"/(case_id+".json")
    if not p.exists():
        return None
    records=read(p)["worlds"]
    tracks=[records[w]["track"] for w in WORLDS]
    static=[]
    all_temporal=[]
    for tr in tracks:
        if not tr["found"]:
            s=np.array([0,35,0,0,0,0],dtype=float)
            t=np.array([0,35,35,35,0,0,0],dtype=float)
        else:
            b=np.asarray(tr["focal_box"])
            z=np.clip([60. if v is None else v for v in tr["depth_m"]],0,80)
            s=np.r_[1,z[-1],(b[0]+b[2])/1600,(b[1]+b[3])/900,(b[2]-b[0])/800,(b[3]-b[1])/450]
            t=np.r_[sum(v is not None for v in tr["depth_m"]),z[:3],
                    np.clip([tr["speed_last2_mps"],tr["speed_linear_mps"],tr["speed_quadratic_mps"]],-12,24)]
        static.append(s)
        all_temporal.append(t)
    if not np.array_equal(static[0],static[1]):
        raise ValueError("Static detector result diverged for identical RGB")
    return static[0],np.stack(all_temporal)


def endpoint_physics(case,lightweight,ego_speed,gap,nominal=None):
    """Use exactly two detections: direct first-to-current matching with no intermediate tracks."""
    base="world-ssdlite" if lightweight else "world-rgb-tracker"
    root=TASK/"results"/base
    records=read(root/"motion"/(case["id"]+".json"))["worlds"]
    out=[]
    for w in WORLDS:
        row=records[w]
        track=row["track"]
        estimate=ego_speed
        if track["found"]:
            # Keep this routine independent of torch/torchvision imports during model fitting.
            old=read(root/"detections"/(row["rgb_ids"][0]+".json"))
            box=np.asarray(old["boxes"],dtype=float).reshape(-1,4)
            if len(box):
                cur=np.asarray(track["focal_box"])
                sz=np.maximum(box[:,2:]-box[:,:2],1)
                cs=np.maximum(cur[2:]-cur[:2],1)
                delta=((box[:,:2]+box[:,2:]-cur[:2]-cur[2:])/2)/cs
                loss=np.linalg.norm(delta,axis=1)+0.8*np.abs(np.log(sz[:,0]/cs[0]))
                loss-=.15*np.log(np.maximum(old["scores"],1e-6))
                k=int(loss.argmin())
                if loss[k]<2:
                    first=1.8*track["intrinsic_focal_px"]/sz[k,0]
                    estimate=ego_speed+(gap-first)/1.5
        out.append(int(analytic_scores(ego_speed,gap,estimate,nominal).argmax()))
    if case.get("history_profile")=="equal_endpoints" and out[0]!=out[1]:
        raise ValueError("A strict first/last-only policy distinguished identical endpoints")
    return np.asarray(out)


def flow_observation(case_id,lightweight=False):
    name="ssdlite" if lightweight else "rcnn"
    p=TASK/f"results/motion-flow-{name}"/(case_id+".json")
    if not p.exists():return None
    data=read(p)["worlds"]
    return np.array([[*data[w]["valid"],*data[w]["scale"],*data[w]["speed_estimates_mps"],
                      data[w]["terminal_speed_mps"]] for w in WORLDS])


def ego_features(case):
    worlds,pairs=library()
    base=worlds[pairs[case["pair_id"]]["world_indices"][0]]
    h=case["ego_states_prefix"]
    ego=ego_at(base,h,case["decision_step"])
    # Absolute pose, reconstruction identifiers, preset speeds and gap type are not inputs.
    return np.r_[ego[3],ego[4],h[-1]["accelerate"],
                 [h[-1-i]["ego_velo"] for i in (2,4,6)]]


def analytic_scores(ego_speed, gap, estimated_speed, nominal=None):
    """Unprivileged 1-D following rule from an estimated distance and speed."""
    if nominal is not None:
        path=np.asarray(nominal)
        t=np.arange(path.shape[1])*.25
        dx=gap+max(0.,float(estimated_speed))*t-path[:,:,0]
        hit=np.any((np.abs(dx)<=3.75)&(np.abs(path[:,:,1])<=1.75),axis=1)
        dist=np.linalg.norm(np.diff(path,axis=1),axis=-1).sum(1)
        return (~hit)*dist/max(dist.max(),1e-6)*100
    v=np.full(2,max(float(ego_speed),0.0))
    targets=np.asarray([max(v[0],5.),0.45*v[0]])
    dist=np.zeros(2)
    hit=np.zeros(2,dtype=bool)
    for i in range(16):
        v += np.clip(targets-v,-2*0.25,1*0.25)
        dist += v*0.25
        lead=gap+max(0.,float(estimated_speed))*(i+1)*0.25
        hit |= lead-dist < 3.75
    return (~hit)*dist/max(dist.max(),1e-6)*100


def collect(profile="constant",channels="fusion",strict=True):
    name="manifest.json" if profile=="constant" else "equal-endpoints.json"
    cases=read(ROOT/name)["cases"]
    anchor=os.environ.get("MOTION_ACTION_MENU","fixed")=="qwen"
    label_file="qwen-menu.json" if anchor else "common-menu.json"
    labels={r["id"]:r for r in read(RESULT/label_file)["rows"]}
    specs=read(ROOT/"native-menu-features.json") if anchor else {}
    data=[]
    source_names=[]
    for case in cases:
        parent=case.get("parent_id",case["id"])
        y=labels[parent]
        nominal=np.asarray(specs[parent]["local_candidate_xy_m"]) if anchor else None
        c=ego_features(case)
        folder=ROOT/"rendered"/case["id"]
        use_vla=channels in ("vla","fusion","lite_vla","lean_vla")
        use_tracker=channels in ("tracker","fusion","lite","lite_vla","lean_vla")
        light=channels in ("lite","lite_vla","lean_vla")
        use_flow=use_tracker and channels!="lean_vla"
        q=vla_observation(folder) if use_vla else None
        rgb=tracker_observation(case["id"],light) if use_tracker else None
        flow=flow_observation(case["id"],light) if use_flow else None
        if (use_vla and q is None) or (use_tracker and rgb is None) or (use_flow and flow is None):
            if strict: raise FileNotFoundError(f"Missing {channels} observation for {case['id']}")
            continue
        s_parts=[c]
        if anchor:
            s_parts.append(nominal[:,[4,8,12,16],:].reshape(-1))
        temporal=[[],[]]
        expert_physics=np.zeros(2,dtype=int)
        flow_physics=np.zeros(2,dtype=int)
        endpoint_policy=np.zeros(2,dtype=int)
        last_two_policy=np.zeros(2,dtype=int)
        static_rule=np.zeros((2,2))
        native_menu=np.zeros(2,dtype=int)
        native_default=0
        stopped_prior_default=0
        if channels=="geometry_upper":
            # Diagnostic upper control only. Its hidden kinematic state is not an RGB result.
            d=case["gap_m"]
            s_parts.append(np.array([d]))
            for j,world in enumerate(WORLDS):
                v=case["speed_m_s"][world]
                temporal[j].append(np.array([v]))
                expert_physics[j]=analytic_scores(c[0],d,v,nominal).argmax()
            static_rule=np.stack([analytic_scores(c[0],d,v,nominal) for v in (1.,4.5)])
            stopped_prior_default=int(analytic_scores(c[0],d,0.,nominal).argmax())
        if use_tracker:
            percept,motion=rgb
            s_parts.append(percept)
            d=float(percept[1])
            static_rule=np.stack([analytic_scores(c[0],d,v,nominal) for v in (1.,4.5)])
            stopped_prior_default=int(analytic_scores(c[0],d,0.,nominal).argmax())
            for j in range(2):
                if use_flow:
                    temporal[j].extend((motion[j],flow[j]))
                estimate=motion[j,-1] if percept[0] else c[0]
                expert_physics[j]=analytic_scores(c[0],d,estimate,nominal).argmax()
                if use_flow:
                    flow_physics[j]=analytic_scores(c[0],d,flow[j,-1] if percept[0] else c[0],nominal).argmax()
                last_two_policy[j]=analytic_scores(c[0],d,motion[j,-3] if percept[0] else c[0],nominal).argmax()
            if use_flow:
                endpoint_policy=endpoint_physics(case,light,c[0],d,nominal)
        if use_vla:
            static_vla,full=q
            if channels not in ("lite_vla","lean_vla"):
                s_parts.append(static_vla[0])
            # Compute shared, nominal menu displacements directly from observable speed.
            controls=longitudinal_menu(np.array([0.,0.,0.,c[0],c[1]]),16)
            metres=np.array([(c[0]+0.25*np.cumsum(u[:,0])).sum()*0.25 for u in controls])
            if anchor:metres=np.linalg.norm(np.diff(nominal,axis=1),axis=-1).sum(1)
            native_default=0 if anchor else int(np.argmin(np.abs(metres-static_vla[1])))
            for j in range(2):
                temporal[j].append(full[j][0])
                if channels not in ("lite_vla","lean_vla"):
                    temporal[j].append(full[j][0]-static_vla[0])
                native_menu[j]=int(np.argmin(np.abs(metres-full[j][1])))
        s=np.concatenate(s_parts)
        t=np.stack([np.concatenate([s,*side]) for side in temporal])
        r=np.array(y["h4"]["score"])
        secondary=np.array(y["h2" if anchor else "h6"]["score"])
        data.append((case["id"],case["group"],case["fold"],s,t,r,secondary,
                     np.asarray(y["h4"]["contact"]),np.asarray(y["h4"]["path_metres"]),
                     expert_physics,flow_physics,native_menu,static_rule,native_default,stopped_prior_default,
                     endpoint_policy,last_two_policy))
        source_names.append(parent)
    if not data: raise ValueError(f"No {channels} cases assembled")
    columns=list(zip(*data,strict=True))
    keys=("id","group","fold","static","temporal","r","r_secondary","contact","metres","physics","flow_rule","native",
          "static_physics","native_default","stopped_prior_default","firstlast","last_two")
    out={k:np.asarray(v) for k,v in zip(keys,columns,strict=True)}
    out["parent"]=np.asarray(source_names)
    return out

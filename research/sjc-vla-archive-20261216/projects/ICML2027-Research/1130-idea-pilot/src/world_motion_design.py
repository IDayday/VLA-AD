"""Physically matched histories with the same current car pose and two possible speeds."""

import argparse
from collections import Counter, defaultdict
import hashlib
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from feedback_data import TASK, save_json
from world_action_menu import clear_trace, ego_at, grouped_splits, longitudinal_menu
from world_pair_physics import DT, ground_model, library, rollout_ego, signed_margin

ROOT = TASK / "inputs/world-motion"
OUT = TASK / "results/world-motion"
SALT = "motion-value-20261201-v1"
SPEED_PAIRS = ((0.5,4.5),(1.0,5.5),(1.5,4.0))


def key(value):
    return hashlib.sha256((SALT+":"+value).encode()).hexdigest()


def choose_approach(world):
    trace = clear_trace(world["sample_slots"][0][0]["trace_file"])
    candidates = []
    for step in range(6,min(21,len(trace))):
        ego = ego_at(world,trace,step)
        if ego is not None and 1.4<=ego[3]<=9.0 and abs(ego[4])<=0.12:
            candidates.append((abs(step-10),abs(ego[4]),step,ego))
    if not candidates:
        return None
    _,_,step,ego = min(candidates,key=lambda x:x[:3])
    return step,ego,trace[:step+1]


def moving_boxes(anchor,yaw,dimensions,speed,relative_times):
    direction = np.array([np.cos(yaw),np.sin(yaw)])
    xy = anchor + (speed*relative_times)[:,None]*direction
    return np.column_stack((xy,np.zeros(len(xy)),np.broadcast_to(dimensions,(len(xy),3)),
                            np.full(len(xy),yaw)))


def gap_geometry(ego,gap_kind):
    v = ego[3]
    gap = {"near":6.5+0.8*v,"middle":9+1.5*v,"far":21+1.8*v}[gap_kind]
    axis = np.array([np.cos(ego[2]),np.sin(ego[2])])
    return ego[:2]+gap*axis, ego[2],gap


def utility(tracks,boxes,seconds):
    last = int(round(seconds/DT))
    metres = np.array([np.linalg.norm(np.diff(path[:last+1,:2],axis=0),axis=1).sum() for path in tracks])
    contact = np.zeros((2,2),dtype=bool)
    clearance = np.full((2,2),np.inf)
    first_hit = np.full((2,2),-1,dtype=int)
    for w,actors in enumerate(boxes):
        for a,path in enumerate(tracks):
            gaps = np.array([signed_margin(ego,other) for ego,other
                             in zip(path[:last+1],actors[:last+1],strict=True)])
            collision = np.flatnonzero(gaps<=0)
            clearance[w,a] = gaps.min()
            if len(collision):
                first_hit[w,a] = int(collision[0])
                contact[w,a] = True
    score = 100*(~contact)*metres[None,:]/max(metres.max(),1e-8)
    default = int(score.mean(0).argmax())
    return {"score":score.tolist(),"contact":contact.tolist(),"clearance_m":clearance.tolist(),
            "first_contact_step":first_hit.tolist(),"path_metres":metres.tolist(),
            "best_fixed":default,"best_by_world":score.argmax(1).tolist(),
            "information_value_pp":float(score.max(1).mean()-score[:,default].mean())}


def run():
    worlds,pairs = library()
    sources = defaultdict(list)
    for pair in pairs.values():
        if pair["classification"]=="empty_vs_single" and pair["config_exact"] and pair["added_actor"]["planner"]=="ConstantPlanner":
            sources[pair["reconstruction"]].append(pair)
    fold = grouped_splits(set(sources))
    cases, labels, excluded = [],[],Counter()
    for group,options in sorted(sources.items()):
        pair = min(options,key=lambda p:key(p["pair_id"]))
        clear = worlds[pair["world_indices"][0]]
        approach = choose_approach(clear)
        if approach is None:
            excluded["no_straight_moving_prefix"]+=1
            continue
        step,ego,trace = approach
        route,_,_ = ground_model(clear["ground_parameters"])
        tree = cKDTree(np.column_stack((route[:,2,3],-route[:,0,3])))
        dim = pair["added_actor"]["wlh_m"]
        past = np.arange(-step,1)*DT
        future = np.arange(25)*DT
        tracks = [rollout_ego(ego,u) for u in longitudinal_menu(ego,len(future)-1)]
        for kind in ("near","middle","far"):
            state_id = "m-"+key(group)[:12]+"-"+kind
            slow,fast = SPEED_PAIRS[int(key(group+":"+kind)[:8],16)%len(SPEED_PAIRS)]
            xy,yaw,gap = gap_geometry(ego,kind)
            histories = [moving_boxes(xy,yaw,dim,v,past) for v in (slow,fast)]
            historical_margin = min(signed_margin([*obs["ego_box"][:2],obs["ego_box"][6]],actor)
                                    for hist in histories for obs,actor in zip(trace,hist,strict=True))
            if historical_margin<=0:
                excluded["earlier_common_path_would_contact"]+=1
                continue
            # The recorded road camera centre path supplies a placement sanity check only.
            max_road_offset = float(max(tree.query(hist[:, :2])[0].max() for hist in histories))
            if max_road_offset>5.0:
                excluded["actor_history_over_5m_from_reconstruction_path"]+=1
                continue
            actors = [moving_boxes(xy,yaw,dim,v,future) for v in (slow,fast)]
            if not np.array_equal(actors[0][0],actors[1][0]):
                raise RuntimeError("Motion alternatives must occupy exactly the same focal pose")
            cases.append({"id":state_id,"pair_id":pair["pair_id"],"group":group,
                          "decision_step":step,"ego_states_prefix":trace,"exposure_steps":[step-6,step-4,step-2,step],
                          "actor_anchor":{"xy_m":xy.tolist(),"yaw_rad":float(yaw)},
                          "speed_m_s":{"slow":slow,"fast":fast},"gap_kind":kind,"gap_m":gap,
                          "min_prefix_foreground_margin_m":float(historical_margin),
                          "max_prefix_road_offset_m":max_road_offset,"fold":fold[group]})
            labels.append({"id":state_id,"pair_id":pair["pair_id"],"group":group,"fold":fold[group],
                           "ego":ego.tolist(),"gap_kind":kind,"menu":["proceed","yield"],
                           "h4":utility(tracks,actors,4),"h6":utility(tracks,actors,6)})
    if len({r["id"] for r in cases})!=len(cases):
        raise ValueError("Duplicate observations")
    manifest = {"schema":1,"salt":SALT,"clock_s":DT,"history_s":1.5,"source_policy":"IL 20261121",
                "semantics":"Same plausible lead car at the same current 3D pose. Only constant motion speed differs.",
                "currency":"All shared scene fields and data-generation speed labels are metadata. A deployed gate may read current RGB and ego only.",
                "source_reconstructions":len(sources),"exclusions":dict(excluded),"cases":cases}
    save_json(ROOT/"manifest.json",manifest)
    save_json(OUT/"common-menu.json",{"action_seconds":4,"secondary_seconds":6,"rows":labels})
    sub = [r for r in labels if r["fold"]<3]
    print("eligible",len(cases),"reconstructions",len({r["group"] for r in cases}),"exclusions",dict(excluded))
    for h in ("h4","h6"):
        values = np.array([r[h]["information_value_pp"] for r in sub])
        print("development",h,len(sub),"reconstructions",len({r["group"] for r in sub}),
              "positive",int((values>1e-8).sum()),"mean opportunity",round(float(values.mean()),4))


if __name__=="__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    run()

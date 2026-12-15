"""Cross actual VLA trajectories with both physical environments using identical controls."""

import argparse
import fcntl
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np

from feedback_data import TASK, save_arrays, save_json
from world_action_menu import ego_at, longitudinal_menu
from world_motion_design import moving_boxes
from world_pair_physics import DT, controls_for_native,library,rollout_ego,signed_margin

ROOT=TASK/"inputs/world-motion"
OUT=TASK/"results/motion-native"


def read(p):
    return json.loads(Path(p).read_text())


def solve(plan,ego):
    packed=np.asarray(plan,dtype=np.float32)
    ident=sha256(packed.tobytes()+np.asarray(ego,dtype=np.float64).tobytes()).hexdigest()
    target=OUT/"controls"/(ident+".npz")
    if not target.exists():
        locks=OUT/"controls/.locks"
        locks.mkdir(parents=True,exist_ok=True)
        with (locks/(ident+".lock")).open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            if not target.exists():
                u=controls_for_native(packed,ego,4)
                save_arrays(target,u=u,ego=ego,native=packed)
    with np.load(target) as record:
        u=record["u"]
    return ident,u,rollout_ego(ego,u)


def evaluate(case,head,include_static):
    folder=ROOT/"rendered"/case["id"]
    if not (folder/"ACTIONS.json").exists():return False
    raw=read(folder/"ACTIONS.json")
    if include_static and not (folder/"REPEATED_CURRENT.json").exists():return False
    output=OUT/head/(case["id"]+".json")
    if output.exists():return True
    worlds,pairs=library()
    pair=pairs[case["pair_id"]]
    world=worlds[pair["world_indices"][0]]
    ego=ego_at(world,case["ego_states_prefix"],case["decision_step"])
    actor=pair["added_actor"]["wlh_m"]
    anchor=case["actor_anchor"]
    boxes=[moving_boxes(np.asarray(anchor["xy_m"]),anchor["yaw_rad"],actor,case["speed_m_s"][w],
                        np.arange(17)*DT) for w in ("slow","fast")]
    candidates=raw["actions"]
    labels=["slow","fast"]
    if include_static:
        static=read(folder/"REPEATED_CURRENT.json")
        extra=[dict(r,world="repeated-current") for r in static["actions"]]
        candidates=[*candidates,*extra]
        labels.append("repeated-current")
    by_seed={}
    ref_u=longitudinal_menu(ego,16)[0]
    ref_path=rollout_ego(ego,ref_u)
    reference=float(np.linalg.norm(np.diff(ref_path[:,:2],axis=0),axis=1).sum())
    for seed in sorted({c["seed"] for c in candidates if c["head"]==head}):
        rows=[c for c in candidates if c["head"]==head and c["seed"]==seed]
        indexed={c["world"]:c for c in rows}
        if set(indexed)!=set(labels):raise ValueError(f"Incomplete native cells for {case['id']}")
        if len({c["expert_noise_sha256"] for c in rows})!=1:raise ValueError("Action noise differs")
        scores=np.zeros((2,len(labels)))
        distance=[]; hits=[]; control_ids=[]; initial=[]
        for j,w in enumerate(labels):
            tag,u,traj=solve(indexed[w]["native_trajectory"],ego)
            control_ids.append(tag)
            initial.append(u[0].tolist())
            metres=float(np.linalg.norm(np.diff(traj[:,:2],axis=0),axis=1).sum())
            distance.append(metres)
            event=[]
            for iw,other in enumerate(boxes):
                gaps=[signed_margin(p,b) for p,b in zip(traj,other,strict=True)]
                hit=min(gaps)<=0
                event.append(hit)
                scores[iw,j]=0. if hit else 100*metres/reference
            hits.append(event)
        a,b=indexed["slow"],indexed["fast"]
        delta=np.asarray(a["native_trajectory"])-np.asarray(b["native_trajectory"])
        public=scores[:,:2]
        value=float(np.diag(public).mean())
        fixed=float(public.mean(0).max())
        by_seed[str(seed)]={"worlds":["slow","fast"],"plans":labels,"scores_pp_of_nominal_proceed":scores.tolist(),
                  "reference_metres":reference,"untruncated_metres":distance,
                  "foreground_contact":np.asarray(hits).T.tolist(),"control_ids":control_ids,
                  "actual_first_controls":initial,"matched_minus_best_fixed_pp":value-fixed,
                  "matched_pp":value,"best_fixed_pp":fixed,"menu_opportunity_pp":float(public.max(1).mean()-fixed),
                  "matched_minus_repeated_current_pp":value-float(scores[:,2].mean()) if include_static else None,
                  "same_text":a["reasoning"]==b["reasoning"],
                  "mean_plan_xy_difference_m":float(np.linalg.norm(delta[:,:2],axis=-1).mean())}
    if not by_seed:raise ValueError("Requested head absent")
    save_json(output,{"id":case["id"],"group":case["group"],"fold":case["fold"],"head":head,
                      "horizon_s":4,"mode":"Commit to native plan, re-track this plan at 4 Hz.",
                      "seeds":by_seed})
    return True


def run(args):
    cases=read(args.manifest)["cases"]
    while True:
        complete=sum(evaluate(c,args.head,not args.no_static) for c in cases)
        print(args.manifest.name,args.head,complete,"/",len(cases),flush=True)
        if complete==len(cases) or not args.follow:break
        time.sleep(30)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest",type=Path,default=ROOT/"manifest.json")
    p.add_argument("--head",choices=("il","rl"),default="rl")
    p.add_argument("--no-static",action="store_true")
    p.add_argument("--follow",action="store_true")
    run(p.parse_args())

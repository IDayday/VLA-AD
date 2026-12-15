"""A second, VLA-native decision menu built exclusively from the shared current image."""

import argparse
import json
from pathlib import Path
import time

import numpy as np

from feedback_data import TASK,save_json
from motion_native import solve
from world_action_menu import ego_at
from world_motion_design import moving_boxes, utility
from world_pair_physics import DT,library

ROOT=TASK/"inputs/world-motion"
OUT=TASK/"results/world-motion/qwen-menu-cases"


def retime(plan,alpha=.4,tau=1.):
    # Start at the original rate. Approach alpha without changing the intended path geometry.
    t=np.arange(51,dtype=float)*.1
    source_time=alpha*t+(1-alpha)*tau*(1-np.exp(-t/tau))
    p=np.vstack((np.zeros((1,3)),plan))
    p[:,2]=np.unwrap(p[:,2])
    res=np.column_stack([np.interp(source_time[1:],t,p[:,i]) for i in range(3)])
    res[:,2]=np.arctan2(np.sin(res[:,2]),np.cos(res[:,2]))
    return res.astype(np.float32)


def case_data(case):
    target=OUT/(case["id"]+".json")
    if target.exists():return True
    folder=ROOT/"rendered"/case["id"]
    receipt=folder/"REPEATED_CURRENT.json"
    if (not receipt.is_file() or
            not (TASK/"results/motion-native/rl"/(case["id"]+".json")).is_file()):return False
    entry=json.loads(receipt.read_text())
    row=next(a for a in entry["actions"] if a["head"]=="rl")
    p=np.asarray(row["native_trajectory"],dtype=np.float32)
    worlds, pairs=library()
    pair=pairs[case["pair_id"]]
    ego=ego_at(worlds[pair["world_indices"][0]],case["ego_states_prefix"],case["decision_step"])
    controls=[]; tracks=[]
    for plan in (p,retime(p)):
        code,_,traj=solve(plan,ego)
        controls.append(code);tracks.append(traj)
    yaw=case["actor_anchor"]["yaw_rad"]
    centre=np.asarray(case["actor_anchor"]["xy_m"])
    dims=pair["added_actor"]["wlh_m"]
    actors=[moving_boxes(centre,yaw,dims,case["speed_m_s"][w],np.arange(17)*DT) for w in ("slow","fast")]
    axis=np.array([[np.cos(ego[2]),-np.sin(ego[2])],[np.sin(ego[2]),np.cos(ego[2])]])
    local=[((path[:,:2]-ego[:2])@axis).tolist() for path in tracks]
    save_json(target,{"id":case["id"],"group":case["group"],"fold":case["fold"],"pair_id":case["pair_id"],
        "seed":row["seed"],"head":"rl","mode":"current-frame native VLA and smoothly retimed version",
        "controls":controls,"target_times_s":"0.4t+0.6(1-exp(-t)); tau=1 s",
        "ego":ego.tolist(),"local_candidate_xy_m":local,"gap_kind":case["gap_kind"],
        "h4":utility(tracks,actors,4),"h2":utility(tracks,actors,2)})
    return True


def run(follow):
    cases=json.loads((ROOT/"manifest.json").read_text())["cases"]
    while True:
        done=sum(case_data(c) for c in cases)
        print("native anchored",done,"/",len(cases),flush=True)
        if done==len(cases):
            rows=[json.loads((OUT/(case["id"]+".json")).read_text()) for case in cases]
            # The learner may inspect its own two plans before choosing. Keep this input
            # table physically distinct from the unavailable world outcomes.
            save_json(ROOT/"native-menu-features.json",{r["id"]:{"local_candidate_xy_m":
                r["local_candidate_xy_m"]} for r in rows})
            save_json(OUT.parent/"qwen-menu.json",{"action_seconds":4,"secondary_seconds":2,"rows":rows})
            return
        if not follow:return
        time.sleep(30)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--follow",action="store_true")
    run(ap.parse_args().follow)

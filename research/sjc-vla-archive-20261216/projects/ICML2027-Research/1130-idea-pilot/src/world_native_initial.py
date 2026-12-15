"""Exchange frozen native plans between naturally matched empty/occupied initial views."""

import argparse
import hashlib
from pathlib import Path

import numpy as np

from feedback_data import TASK,save_arrays,save_json
from world_pair_physics import DT,actor_states,controls_for_native,library,rollout_ego,start_ego
from world_action_menu import grouped_splits,payoff


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--head",choices=("il","rl"),required=True)
    ap.add_argument("--seed",type=int,default=20261122)
    args=ap.parse_args()
    out=TASK/f"results/world-value/natural-initial-{args.head}-{args.seed}"
    out.mkdir(parents=True,exist_ok=True)
    worlds,pairs=library()
    bank=TASK/"inputs/world-pairs/first_actions.npz"
    with np.load(bank) as f:
        choose=np.flatnonzero(f["constant_actor"])
        head=list(f["head"]).index(args.head.encode())
        seed=list(f["seed"]).index(args.seed)
        plans=f["native"][choose,:,head,seed]
        ids=f["pair_id"][choose]
        explanations=f["text"][choose,:,head,seed]
    folds=grouped_splits({pairs[i]["reconstruction"] for i in ids})
    all_rows=[]
    for i,case_id in enumerate(ids):
        case=pairs[case_id]
        clear,traffic=[worlds[k] for k in case["world_indices"]]
        ego=start_ego(clear)
        tracks=[]
        for world,plan in zip((clear,traffic),plans[i],strict=True):
            raw=plan.tobytes()+ego.tobytes()
            tag=hashlib.sha256(raw).hexdigest()
            p=out/"controls"/(tag+".npz")
            if p.exists():
                with np.load(p) as a: u=a["u"]
            else:
                u=controls_for_native(plan,ego,4.0)
                save_arrays(p,u=u,native=plan,ego=ego)
            tracks.append(rollout_ego(ego,u))
        actor=actor_states(traffic,np.arange(17))[:,0]
        try:
            outcome=payoff(tracks,actor,4)
        except ValueError:
            if any(np.linalg.norm(np.diff(path[:,:2],axis=0),axis=1).sum()>1e-4 for path in tracks):
                raise
            outcome={"score":[[0.,0.],[0.,0.]],"opportunity_pp":0.,
                     "treated_contact":[False,False],"forward_metres":[0.,0.]}
        r=np.asarray(outcome["score"])
        matched=float(np.diag(r).mean())
        all_rows.append({"pair_id":str(case_id),"group":case["reconstruction"],"fold":folds[case["reconstruction"]],
                         "head":args.head,"seed":args.seed,"text_identical":bool(explanations[i,0]==explanations[i,1]),
                         "native_xy_mean_delta_m":float(np.linalg.norm(plans[i,0,:,:2]-plans[i,1,:,:2],axis=1).mean()),
                         "first_exec_xy_delta_m":float(np.linalg.norm(tracks[0][1,:2]-tracks[1][1,:2])),
                         "matched_pp":matched,"matched_minus_best_fixed_pp":matched-float(r.mean(0).max()),
                         "opportunity_pp":outcome["opportunity_pp"],"outcome":outcome})
        if (i+1)%32==0: print(i+1,"/",len(ids),flush=True)
    save_json(out/"result.json",{"covered":len(all_rows),"source":"archived native greedy Qwen plans",
              "target":"4 s tracker commitment to the initial plan, optional foreground actor contact only",
              "new_measurement":"Each observed control sequence is applied numerically unchanged in both worlds.",
              "rows":all_rows})


if __name__=="__main__":
    main()

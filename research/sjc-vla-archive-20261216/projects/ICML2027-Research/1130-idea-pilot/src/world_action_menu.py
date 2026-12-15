"""Fixed, single-observation-available longitudinal decisions for matched traffic worlds."""

import argparse
from collections import Counter, defaultdict
from functools import lru_cache
import hashlib
import json
from pathlib import Path

import numpy as np

from feedback_data import TASK, save_json
from world_pair_physics import (DT, actor_states, library, rollout_ego, signed_margin,
                                start_ego, wheelbase)

ROOT = TASK / "results/world-value"
TIMES = tuple(range(0,33,4))
MODES = ("proceed","yield")


def longitudinal_menu(ego, steps):
    """Hold the common initial steering; identical numerical controls in both worlds."""
    initial_speed = max(float(ego[3]),0.0)
    targets = [max(initial_speed, 5.0), 0.45*initial_speed]
    outputs = []
    for target in targets:
        speed = initial_speed
        commands = []
        for _ in range(steps):
            acceleration = float(np.clip((target-speed)/DT, -2.0, 1.0))
            commands.append([acceleration,0.0])
            speed += acceleration*DT
        outputs.append(np.asarray(commands))
    return outputs


@lru_cache(maxsize=16)
def clear_trace(path):
    with Path(path).open() as stream:
        return [json.loads(line)["input"]["ego_observation"] for line in stream]


def ego_at(world, trace, step):
    if step == 0:
        return start_ego(world)
    obs = trace[step]
    if abs(obs["ego_velo"]) <= 0.15:
        return None
    yaw = obs["ego_box"][6]
    prior_yaw = trace[step-1]["ego_box"][6]
    dyaw = np.arctan2(np.sin(yaw-prior_yaw), np.cos(yaw-prior_yaw))
    steer = np.arctan(-dyaw*wheelbase()/(DT*obs["ego_velo"]))
    return np.array([*obs["ego_box"][:2],yaw,obs["ego_velo"],steer])


def payoff(tracks, objects, horizon):
    steps = int(horizon/DT)
    distances, contact, clearance = [], [], []
    for full in tracks:
        path = full[:steps+1]
        # Physical forward displacement along the initial heading, in metres.
        axis = np.array([np.cos(path[0,2]),np.sin(path[0,2])])
        distances.append(max(0.0, float((path[-1,:2]-path[0,:2]) @ axis)))
        sep = [signed_margin(p,box) for p,box in zip(path,objects[:steps+1],strict=True)]
        clearance.append(float(min(sep)))
        contact.append(bool(min(sep)<=0))
    ref = max(distances)
    if ref <= 1e-6:
        raise ValueError("Both commanded actions have zero forward displacement")
    # The controlled endpoint is contact with the added vehicle.
    # Common background / full-episode safety remain separate endpoints.
    metres = np.array([distances,np.asarray(distances)*(~np.array(contact))])
    score = 100*metres/ref
    opt = score.max(axis=1).mean()
    best_fixed = score.mean(axis=0).max()
    return {"forward_metres":distances,"treated_contact":contact,"treated_clearance_m":clearance,
            "score":score.tolist(),"opportunity_pp":float(opt-best_fixed),
            "best_fixed":int(score.mean(axis=0).argmax()),"best_by_world":score.argmax(axis=1).tolist()}


def grouped_splits(groups):
    by_dataset = defaultdict(set)
    for group in groups:
        by_dataset[group.split("/")[0]].add(group)
    folds = {}
    for names in by_dataset.values():
        ordered = sorted(names,key=lambda g:hashlib.sha256(("hugsim-visual-value-v1:"+g).encode()).digest())
        folds.update({name:i%5 for i,name in enumerate(ordered)})
    return folds


def run():
    worlds, pairs = library()
    strict = [p for p in pairs.values() if p["classification"]=="empty_vs_single" and p["config_exact"]
              and p["added_actor"]["planner"]=="ConstantPlanner"]
    folds = grouped_splits({p["reconstruction"] for p in strict})
    rows, skipped = [], Counter()
    for pair in sorted(strict,key=lambda p:(p["reconstruction"],p["pair_id"])):
        clear, traffic = [worlds[i] for i in pair["world_indices"]]
        trace = clear_trace(clear["sample_slots"][0][0]["trace_file"])
        last = min(32,len(trace)-1)
        objects = actor_states(traffic,np.arange(last+25))[:,0]
        for step in range(last+1):
            obs = trace[step]
            if abs(obs["timestamp"]-step*DT)>1e-7:
                raise ValueError("Clear input time is not the nominal recorded decision step")
            pos = [*obs["ego_box"][:2],obs["ego_box"][6]]
            if signed_margin(pos,objects[step])<=0:
                skipped["prefix_has_contact"] += sum(i>=step and i<=last for i in TIMES)
                break
            if step not in TIMES:
                continue
            ego = ego_at(clear,trace,step)
            if ego is None:
                skipped["later_steering_underdetermined"]+=1
                continue
            tracks = [rollout_ego(ego,u) for u in longitudinal_menu(ego,24)]
            record = {"pair_id":pair["pair_id"],"group":pair["reconstruction"],"fold":folds[pair["reconstruction"]],
                      "step":step,"seconds":step*DT,"ego":ego.tolist(),"nav":int(obs["command"]),
                      "clear":clear["scenario"],"traffic":traffic["scenario"],
                      "dataset":pair["dataset"],"actor":objects[step].tolist()}
            for h in (4,6):
                record[f"h{h}"] = payoff(tracks,objects[step:],h)
            rows.append(record)
    save_json(ROOT/"menu-rows.json",rows)
    save_json(ROOT/"menu-protocol.json",{
        "source_pairs":len(strict),"groups":len(folds),"time_steps":TIMES,"dt_s":DT,
        "eligible_state_pairs":len(rows),"skipped":dict(skipped),"driving_trace":"Qwen IL 20261121 clear",
        "split":folds,"modes":list(MODES),"mode_definition":
        "Hold initial steering, proceed toward max(initial speed,5m/s) at up to +1m/s²; "
        "yield toward 45% of initial speed at up to -2m/s².",
        "primary_horizon_s":4,"secondary_horizon_s":6,"commitment":"No further replan inside each horizon.",
        "endpoint":"Forward metres, zeroed on contact with the added vehicle; normalized by best nominal progress.",
        "boundaries":"Evaluates encounters with the added traffic actor; no score for static background or other road rules.",
    })
    # Folds 0..2 are available for development; never use held-out rows to revise the menu.
    train = [r for r in rows if r["fold"] in (0,1,2)]
    for h in (4,6):
        for label,sub in (("initial",[r for r in train if r["step"]==0]),("all-grid",train)):
            value = np.array([r[f"h{h}"]["opportunity_pp"] for r in sub])
            print(label,h,len(sub),f"{np.mean(value>0):.1%} reversals, mean opportunity {value.mean():.3f} pp",flush=True)


if __name__=="__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    run()

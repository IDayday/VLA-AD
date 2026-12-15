"""Verify the original B whole-population forecasts with the numerical-only loader."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import multiprocessing
from pathlib import Path

import numpy as np
import torch

from anchor_explore import TASK,read,unchanged
from bc_expand import array,bind,mapper
from human_anchor_assets import load_B
from human_same_anchor_study import HISTORY,LOCK,NUMERIC,ORIGINAL,ROOT,blocked_open


def forbidden():
    config=read(ORIGINAL)
    origin=TASK/config["freeze"]
    initial=read(origin)
    legacy=TASK/initial["reference"]["checkpoint"]
    archive=read(legacy)
    base=TASK/archive["programs"]["base-policy"]["path"]
    cases={ORIGINAL.resolve(),origin.resolve(),legacy.resolve(),base.resolve(),HISTORY.resolve()}
    cases.update((base.parent/item["path"]).resolve() for name,item in read(base)["weights"].items() if name.startswith("drivor-"))
    cases.update((TASK/k).resolve() for k in initial["dependencies"] if k.endswith(".json") and k not in
                 {p["path"] for p in read(NUMERIC)["programs"].values()})
    previous=read(HISTORY)["roles"]["B"]
    for proto in ("v1","v2"):
        cases.add((TASK/previous["NAVTEST"]["official"][proto]["native"]["path"]).resolve())
    for release in (previous["WOD"]["receipt"],previous["HUGSIM"]["receipt"]):
        cases.add((TASK/release["path"]).resolve())
    return cases


@torch.inference_mode()
def predict(work):
    split,members,blacklisted=work
    torch.set_num_threads(1)
    checks=blocked_open(blacklisted)
    values=np.empty((len(members),8,3),np.float32)
    if split=="TEST":
        observations=mapper("TEST")
        state=array("TEST","aux")
    with checks[0],checks[1]:
        actor=load_B(bind(NUMERIC))
        if split=="TEST":
            for start in range(0,len(members),32):
                idx=members[start:start+32]
                x=observations.gather(idx)
                h=torch.from_numpy(np.array(state[idx],copy=True))
                for i in range(len(idx)):
                    values[start+i]=actor(x["z"][i:i+1],x["query"][i:i+1],h[i:i+1]).numpy()[0]
        else:
            for i,path in enumerate(members):
                with np.load(path,allow_pickle=False) as f:
                    raw=tuple(torch.from_numpy(f[k])[None] for k in ("z","query","aux"))
                values[i]=actor(*raw).numpy()[0]
    return values


def verify(split):
    reference=read(HISTORY)["roles"]["B"]
    denied=forbidden()
    if split=="TEST":
        asset=reference["NAVTEST"]["prediction"]
        keys=array("TEST","token").astype(str)
        actual_map=read(TASK/asset["path"])
        indices=np.arange(len(keys))
        expected=12146
    else:
        receipt=reference["WOD"]["receipt"]
        official=read(TASK/receipt["path"])
        asset=official["predictions"]
        native=read(TASK/asset["path"])
        telemetry=read(TASK/native["paired_feature_manifest"]["path"])["frames"]
        actual_map=native["trajectories"]
        keys=np.asarray(sorted(actual_map))
        if set(telemetry)!=set(keys):
            raise ValueError("Original B native output and independent causal validation roster differ")
        indices=np.asarray([str(TASK/telemetry[key]["feature"]["path"]) for key in keys])
        expected=479
    if (len(keys)!=expected or len(set(keys.tolist()))!=expected or len(actual_map)!=expected
            or asset["sha256"]!=bind(TASK/asset["path"])["sha256"]):
        raise ValueError("Invalid original exact B benchmark population")
    tasks=[(split,b,denied) for b in np.array_split(indices,10) if len(b)]
    with ProcessPoolExecutor(max_workers=len(tasks),mp_context=multiprocessing.get_context("spawn")) as jobs:
        new=np.concatenate(list(jobs.map(predict,tasks)))
    old=np.asarray([actual_map[key] for key in keys],np.float32)
    changed=int((new.view(np.uint32)!=old.view(np.uint32)).any(axis=(1,2)).sum())
    residual=float(np.abs((old-new)).max())
    if changed or residual!=0.:
        raise ValueError(f"Numerical-only B differs from {changed} real trajectories with maximum scalar difference {residual}")
    result={"B_exact_prior_forecasts":asset,"causal_population":expected,"all_distinct_frozen_inputs":True,
            "same_output_for_every_observation_bitwise":True,"maximum_absolute_axis_value_difference":residual,
            "different_command_observations":changed,"shared_numeric_assets":bind(NUMERIC),"experimental_family":bind(LOCK),
            "legacy_event_inputs_and_DrivoR_paths_artificially_denied":len(denied),
            "fingerprint_ordered_f32_pose_bytes_sha256":hashlib.sha256(new.tobytes()).hexdigest()}
    unchanged(ROOT/("B-exact-"+split+".json"),result)
    print(split,expected,changed,residual,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("scope",choices=("TEST","WOD"))
    verify(p.parse_args().scope)

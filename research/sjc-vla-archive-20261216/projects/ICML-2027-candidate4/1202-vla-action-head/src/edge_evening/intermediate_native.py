"""Run and audit the four fixed physical commands on a recording-balanced source panel."""

import argparse
from datetime import datetime, timezone
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
import torch

from local_locomotion import TASK
from transfer_new import digest, read, unchanged


ROOT = TASK / "runtime/edge-intermediate-native"
REGISTRATION = TASK / "research/edge-intermediate-native.md"
PACKAGE = TASK / "delivery/edge-g2-94-92"
SCORE = TASK / "src/score_candidates.py"
SIZE = 1024
FRACTIONS = np.array((0., 1/3, 2/3, 1.), dtype=np.float32)
ARMS = ("hard", "one-third", "two-thirds", "direct")
METRICS = ("no_at_fault_collisions", "drivable_area_compliance", "driving_direction_compliance",
           "traffic_light_compliance", "ego_progress", "time_to_collision_within_bound", "comfort", "history_comfort", "lane_keeping")


def freeze():
    p = ROOT / "freeze.json"
    assets = [REGISTRATION, Path(__file__), PACKAGE / "predict.py", PACKAGE / "policy.json", SCORE]
    files = {str(f.relative_to(TASK)): digest(f) for f in assets}
    lock = {"assets": files, "size": SIZE, "arms": list(ARMS), "lambda": [0, "1/3", "2/3", 1],
            "source_role": "A", "protocols": {"v1": "score", "v2": "score_no_ec"}}
    if not p.is_file():
        unchanged(p, {**lock, "frozen_utc": datetime.now(timezone.utc).isoformat()})
    if {k: v for k, v in read(p).items() if k != "frozen_utc"} != lock:
        raise ValueError("Changed fixed intermediate-action scientific configuration")
    return digest(p)


def interpolate(hard, direct):
    pair = np.stack((hard, direct), axis=1)
    wp = np.column_stack((1-FRACTIONS[1:-1], FRACTIONS[1:-1]))
    wp = wp / wp.sum(1, keepdims=True)
    wp = wp[None, :, :, None]
    delta = pair[:, None]
    xy = (delta[..., :2] * wp[..., None]).sum(2)
    sine = (np.sin(delta[..., 2]) * wp).sum(2)
    cosine = (np.cos(delta[..., 2]) * wp).sum(2)
    inner = np.concatenate((xy, np.arctan2(sine,cosine)[...,None]), axis=-1)
    return np.concatenate((hard[:,None], inner, direct[:,None]), axis=1)


def export(smoke):
    from capture import TRAIN, arrays, bound_train, past_state, plan_rows
    from hug_fixed_readout import ROOT as POLICIES, load_policy

    lock = freeze(); torch.set_num_threads(6)
    m, index, _, proof = bound_train("sft-g2", "fit")
    data = np.load(TRAIN / "session.npy", mmap_mode="r", allow_pickle=False)[index].astype(str)
    ids = plan_rows(m.tokens, data, SIZE)
    requested = 4 if smoke else SIZE
    ids = ids[:requested]; tokens = m.tokens[ids].astype(str); sessions = data[ids]
    if len(ids) != requested or (not smoke and len(set(sessions)) != 85):
        raise ValueError("Source A panel lost balanced recording coverage")
    aux = past_state(index[ids])
    actor = load_policy(POLICIES / "local-nominee/isolated/policy.json")
    plans = []
    with torch.inference_mode():
        for start in range(0,len(ids),48):
            part = slice(start,start+48)
            cloud = m.gather(ids[part]); p = actor.details(cloud["z"], cloud["query"], torch.from_numpy(aux[part]))["options"]
            physical = interpolate(p["same-epsilon-hard"],p["drivor-mean"])
            if not np.array_equal(physical[:,1].view(np.uint32),p["same-epsilon-ungated"].view(np.uint32)):
                raise ValueError("The registered one-third proposal differs from the deployed ungated arm")
            plans.append(physical)
    directory = ROOT / ("engineering" if smoke else "A")
    output = directory / "commands.npz"
    arrays(output,tokens=tokens,recordings=sessions,poses=np.concatenate(plans),candidate_ids=np.tile(np.arange(4),(len(tokens),1)))
    unchanged(directory / "actions.json", {"freeze":lock,"observations":proof,"scenes":len(tokens),"recordings":len(set(sessions)),
                                           "payload_sha256":digest(output),"same_epsilon_one_third_bitwise":True})


def native(protocol,smoke):
    lock = freeze(); directory=ROOT/("engineering" if smoke else "A")
    actions=directory/"commands.npz"; p=read(directory/"actions.json")
    if (p["freeze"],p["payload_sha256"]) != (lock,digest(actions)):
        raise ValueError("Changed frozen four-action panel")
    out=directory/protocol
    if out.is_dir():
        return
    with TemporaryDirectory(dir=directory) as state:
        stage=Path(state)/f"intermediate-{protocol}"
        subprocess.run([sys.executable,"-Bu",str(SCORE),"--protocol",protocol,"--split","TRAIN","--input",str(actions),"--output",str(stage),
                        "--workers", "1" if smoke else "12", "--batch-size","4","--verify-per-scene","2"],check=True)
        stage.rename(out)


def interval(delta, inverse, draws, counts):
    x = draws@np.bincount(inverse,weights=delta)/(draws@counts)
    return {"difference":float(delta.mean()),"ci95":np.quantile(x,[.025,.975]).tolist()}


def report(smoke):
    lock=freeze(); home=ROOT/("engineering" if smoke else "A"); p=home/"commands.npz"
    with np.load(p,allow_pickle=False) as raw:
        tokens=raw["tokens"]; sessions=raw["recordings"]; ids=raw["candidate_ids"]
    groups,inverse,counts=np.unique(sessions,return_inverse=True,return_counts=True)
    draws=np.random.default_rng(271308).multinomial(len(groups),np.full(len(groups),1/len(groups)),size=10000)
    results={}
    for protocol,score in (("v1","score"),("v2","score_no_ec")):
        root=home/protocol; proof=root/"complete.json"; x=read(proof)
        tests={k:digest(root/k)==h for k,h in x["files_sha256"].items()}
        if (x["input_sha256"]!=digest(p) or not all(tests.values()) or (x["scenes"],x["candidates_per_scene"],x["verified"])!=(len(tokens),4,2*len(tokens))
                or not np.array_equal(tokens,np.load(root/"tokens.npy")) or not np.array_equal(ids,np.load(root/"candidate_ids.npy"))):
            raise ValueError("The native protocol does not prove exactly the four declared real commands")
        values=np.load(root/"metrics.npy"); names=x["metric_names"]
        if len(values)!=len(tokens) or not np.isfinite(values).all():
            raise ValueError("Native action scores incomplete")
        pairs={}
        for key in (*METRICS,score):
            if key not in names:
                continue
            actual=values[:,:,names.index(key)]; endpoints=actual[:,[0,3]]
            proxy=endpoints[:,0,None]*(1-FRACTIONS[1:-1])+endpoints[:,1,None]*FRACTIONS[1:-1]
            inner=actual[:,1:-1]; error=inner-proxy
            pairs[key]={"linear":proxy.mean(0).tolist(),"actual":actual.mean(0).tolist(),
                        "actual_minus_linear_pp":[interval(100*e,inverse,draws,counts) for e in error.T],
                        "mid_below_both_endpoints":[int(v) for v in (inner<endpoints.min(1,keepdims=True)-1e-6).sum(0)],
                        "mid_above_both_endpoints":[int(v) for v in (inner>endpoints.max(1,keepdims=True)+1e-6).sum(0)]}
        score_pp=100*values[:,:,names.index(score)]
        avoid=score_pp.max(1)-score_pp[:,[0,3]].max(1)
        results[protocol]={"native":digest(proof),"metrics":pairs,"four_minus_fixed_one_third_pp":interval(score_pp.max(1)-score_pp[:,1],inverse,draws,counts),
                           "four_minus_endpoint_oracle_pp":interval(avoid,inverse,draws,counts),"endpoints_beaten_gt2_recordings":len(set(sessions[avoid>2.])),
                           "endpoints_beaten_gt2_scenes":int((avoid>2.).sum())}
    supportive=all(v["four_minus_fixed_one_third_pp"]["ci95"][0]>.5 for v in results.values()) and any(
        v["four_minus_endpoint_oracle_pp"]["ci95"][0]>.10 and v["endpoints_beaten_gt2_recordings"]>=10 for v in results.values())
    result={"status":"DSW_NATIVE_FOUR_ACTION_SMOKE" if smoke else "SOURCE_A_OPPORTUNITY_GATE_PASSED" if supportive else "STOP_NO_CROSS_RECORDING_INTERIOR_OPPORTUNITY",
            "frozen":lock,"actions":digest(p),"scenes":len(tokens),"recordings":len(groups),"results":results}
    unchanged(home/"paired.json",result)
    print(result["status"],{k:{m:v[m] for m in ("four_minus_fixed_one_third_pp","four_minus_endpoint_oracle_pp","endpoints_beaten_gt2_recordings")} for k,v in results.items()},flush=True)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("export","score","pair"));p.add_argument("--protocol",choices=("v1","v2"));p.add_argument("--smoke",action="store_true")
    args=p.parse_args()
    if args.action=="export": export(args.smoke)
    elif args.action=="score": native(args.protocol,args.smoke)
    else: report(args.smoke)

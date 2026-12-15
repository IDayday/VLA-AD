"""Repeat the matched HUG control on the original ranked devices; evaluate the signed v1 fallback once."""

import argparse
from collections import defaultdict
import os
from pathlib import Path
import socket
from unittest.mock import patch

import numpy as np
import torch

import anchor_hug
from anchor_explore import TASK, digest, read, unchanged, validated_score
from bc_expand import bind
from hug_panel_replication import paired
from hug_search import RUNTIME, episode
import six_hard_closure as fitted

ROOT = fitted.ROOT / "same-hardware"
HARD_OUTPUT = ROOT / "hard-replay"
AUTHORITY = ROOT / "frozen.json"
PLAN = TASK / "research/edge-six-proposal-common-node-repeat.md"
A_PACKAGE = TASK / "delivery/edge-g2-a-six-v1"
A_NAME = "six-drivor-v1-e25-a17"
A_HOME = fitted.HOME / A_NAME
A_CHECKS = ROOT / "fallback-A"
A_POLICY = TASK / read(A_PACKAGE/"model.json")["policy"]["path"]
A_ACTOR = TASK / read(A_PACKAGE/"model.json")["actor"]["path"]


def as_old(arm, directory):
    return [read(directory/f"worker-{i:03d}"/(arm+".device.json")) for i in range(16)]


def fallback_model(name):
    if name != A_NAME:
        raise ValueError("Only the previously signed v1 fallback is eligible")
    fixed = read(A_PACKAGE/"model.json")
    proof = read(TASK / fixed["source"]["path"])
    v1 = proof["native_v1"]
    initial = proof["physical"]
    if (fixed["policy"] != bind(A_POLICY) or fixed["actor"] != bind(A_ACTOR)
            or fixed["source"] != bind(TASK / fixed["source"]["path"]) or v1["value"] < 94
            or bind(TASK / initial["path"]) != initial or initial["sha256"] != v1["forecast_sha256"]):
        raise ValueError("The final observed v1 actor changed its signed real inputs or policy")
    if v1 != validated_score(TASK/v1["native_receipt"], "v1-e25-a17", initial["sha256"], "v1"):
        raise ValueError("The fallback must use the same accepted and complete real NAVTEST rollout")
    entry = A_HOME/"hug-entry.json"
    unchanged(entry, {"kind":"custom", "method":A_NAME, "weights":str(A_POLICY), "weights_sha256":digest(A_POLICY),
                      "plugin":str(A_ACTOR), "plugin_sha256":digest(A_ACTOR)})
    return A_NAME, A_POLICY


def register():
    fallback_model(A_NAME)
    b = fitted.prepare()
    initial = as_old(fitted.B, fitted.MAIN)
    ordered = [x["uuid"] for x in initial]
    first = fitted.ROOT/"first-full-paired.json"
    if (len(set(ordered)) != 16 or read(first)["actual"][fitted.B] != b["old_full_hug"]
            or read(first)["actual"][fitted.HARD] != bind(fitted.NEW/"complete.json")):
        raise ValueError("The original genuine cross-node comparison is required")
    value = {
        "definition": bind(PLAN), "prior_comparison":bind(first), "interpolation_alternate_actor":bind(fitted.ACTOR),
        "interpolation_alternate_policy":bind(fitted.CONFIG), "one_registered_hard_rerun":True,
        "original_ranked_devices":ordered,"hard_node":fitted.REPEAT_NODE,"A_node":fitted.HARD_NODE,
        "A_model":bind(A_PACKAGE/"model.json"),"A_HUG_entry":bind(A_HOME/"hug-entry.json"),"A_single_full":True,
        "population":b["full_roster"],"A_balancing_never_changes_weights":True,
    }
    unchanged(AUTHORITY, value)
    return value


def run_hard():
    registered = register()
    if not socket.gethostname().startswith(registered["hard_node"]+"-"):
        raise ValueError("The hard action repeat must use the original B physical node")
    ordered = registered["original_ranked_devices"]
    if ordered != [r["uuid"] for r in as_old(fitted.B, fitted.REPEAT)]:
        raise ValueError("The first B repeat did not use its original ranked devices")
    active = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
    available = {str(torch.cuda.get_device_properties(i).uuid): v for i,v in enumerate(active)}
    if torch.cuda.device_count()!=16 or set(ordered) != set(available):
        raise ValueError("The new hard repeat was not assigned the original B's actual 16 cards")
    devices = ",".join(available[r] for r in ordered)
    receipt = ROOT/"hard-authority.json"
    unchanged(receipt, {"full_nomination":fitted.HARD,"study":bind(AUTHORITY),"run_once":True})
    with (patch.dict(os.environ,{"CUDA_VISIBLE_DEVICES":devices}),
          patch.object(anchor_hug,"ROOT",fitted.ROOT), patch.object(anchor_hug,"ACTOR",fitted.ACTOR),
          patch.object(anchor_hug,"model",fitted.model),patch.object(anchor_hug,"SELECTION",receipt),
          patch.object(anchor_hug.hug,"ROOT",HARD_OUTPUT)):
        anchor_hug.launch(fitted.HARD, "full")
    location = HARD_OUTPUT / fitted.CONTROLLER / fitted.HARD / "full"
    if (digest(location/"protocol.json") != digest(fitted.NEW/"protocol.json")
            or ordered != [row["uuid"] for row in as_old(fitted.HARD, location)]):
        raise ValueError("The repeated hard-mean policy differs in plans, seed, or device placement")


def run_A(phase):
    registered = register()
    if phase == "full" and not socket.gethostname().startswith(registered["A_node"]+"-"):
        raise ValueError("Use the authorized released node for the single fallback A long run")
    from hug_readout import module
    from anchor_explore import PACKAGE
    binding = read(A_PACKAGE/"model.json")
    locked = read(TASK/binding["source"]["path"])
    forecasts = read(TASK/locked["physical"]["path"])
    torch.set_num_threads(1)
    actor = module("fallback_A_exact_source",A_ACTOR).load_policy(A_POLICY)
    with np.load(PACKAGE/"example-features.npz",allow_pickle=False) as true_inputs:
        t = true_inputs["tokens"].tolist()
        z,q,h = [torch.from_numpy(true_inputs[k]) for k in ("z","query","aux")]
    with torch.inference_mode():
        computed = torch.cat([actor(z[i:i+1],q[i:i+1],h[i:i+1]) for i in range(len(t))]).numpy()
    if not np.array_equal(computed.view(np.uint32), np.asarray([forecasts[k] for k in t], np.float32).view(np.uint32)):
        raise ValueError("The live HUG fallback actor must reproduce the signed real NAVTEST export")
    unchanged(A_CHECKS/"hug-proofs"/(A_NAME+".json"),{"checkpoint":digest(A_POLICY),"actor":digest(A_ACTOR),
              "N_real_NAVTEST_actor_bitwise_poses":len(t),"prediction_sha":locked["physical"]["sha256"]})
    ready = A_CHECKS/"authority.json"
    unchanged(ready,{"full_nomination":A_NAME,"study":bind(AUTHORITY),"same_original_A_v1_actor":True})
    with (patch.object(anchor_hug,"ROOT",A_CHECKS),patch.object(anchor_hug,"ACTOR",A_ACTOR),
          patch.object(anchor_hug,"model",fallback_model),patch.object(anchor_hug,"SELECTION",ready)):
        anchor_hug.launch(A_NAME,phase)


def compare():
    registered = register()
    location = HARD_OUTPUT / fitted.CONTROLLER / fitted.HARD / "full"
    cases = read(Path(registered["population"]["path"]))
    if len(cases)!=436 or digest(Path(registered["population"]["path"]))!=registered["population"]["sha256"]:
        raise ValueError("Different real HUG full roster")
    items = {"B_original":(fitted.B, fitted.MAIN), "B_repeat":(fitted.B, fitted.REPEAT),
             "hard_other_node":(fitted.HARD,fitted.NEW),"hard_same_node":(fitted.HARD,location)}
    entries = {k:bind(d/"complete.json") for k,(_,d) in items.items()}
    fixed = (fitted.CONTROLLER,436,81,16)
    layouts = {}
    for tag,(arm,run) in items.items():
        receipt = read(run/"complete.json")
        if (tuple(receipt[x] for x in ("controller","scenes","reconstructions","devices")) != fixed
                or receipt["protocol_sha256"] != digest(run/"protocol.json")):
            raise ValueError("An expected once-through full HUG execution is incomplete")
        layouts[tag] = as_old(arm,run)
    for tag in ("B_original","B_repeat","hard_same_node"):
        if [c["uuid"] for c in layouts[tag]] != registered["original_ranked_devices"]:
            raise ValueError("The three common-node runs need identical physical device order")
    if len({c["torch"] for x in layouts.values() for c in x})!=1:
        raise ValueError("Framework changed across paired native HUG runs")
    if (digest(fitted.REPEAT/"protocol.json") != digest(fitted.MAIN/"protocol.json")
            or digest(location/"protocol.json") != digest(fitted.NEW/"protocol.json")):
        raise ValueError("Original and repeated native runtime declarations differ")
    unpacked = {n:dict(episode(d/"episodes"/tag/i["scenario_id"]/"accepted.json") for i in cases)
                for n,(tag,d) in items.items()}
    groups = defaultdict(list)
    excluded = {a["reconstruction"] for a in anchor_hug.roster()}
    for item in cases:
        token=item["scenario_id"]
        groups["full"].append(token)
        groups[item["dataset"]].append(token)
        if item["reconstruction"] not in excluded:
            groups["independent_from_32_reconstructions"].append(token)
    report = {}
    relatives = (("B_original","hard_same_node"),("B_repeat","hard_same_node"),
                 ("hard_same_node","hard_other_node"),("B_repeat","B_original"))
    for name,scenes in groups.items():
        scores = {k:float(np.mean([r[t]["metrics"]["hdscore"] for t in scenes])) for k,r in unpacked.items()}
        report[name] = {"n":len(scenes),"actual_HD":scores,
                        "B_average_two":(scores["B_original"]+scores["B_repeat"])/2,
                        "hard_average_two":(scores["hard_other_node"]+scores["hard_same_node"])/2,
                        "paired":{a+"_minus_"+b:paired(unpacked,a,b,scenes) for a,b in relatives}}
    unchanged(ROOT/"four-runs.json",{"frozen":bind(AUTHORITY),"complete_native_executions":entries,
                                    "native_physical_card_layout":layouts,"once_each_no_run_selection":True,"groups":report})
    print(report["full"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("prepare","hard-same-node","A-smoke","A-full","compare"))
    mode=p.parse_args().mode
    if mode.startswith("A-"):
        run_A(mode[2:])
    else:
        {"prepare":register,"hard-same-node":run_hard,"compare":compare}[mode]()

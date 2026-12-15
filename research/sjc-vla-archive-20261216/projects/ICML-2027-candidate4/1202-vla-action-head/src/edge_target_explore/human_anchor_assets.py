"""Load the exact shared A/B numerical assets, including only human-recorded reference heads."""

import json
from types import SimpleNamespace

import torch

from navhard_selector_actor import checked,load_module


def load_ensemble(asset_manifest):
    stamp=json.loads(checked(asset_manifest).read_bytes())
    loader={k:load_module("human_anchor_"+k.replace("-","_"),checked(v)) for k,v in stamp["programs"].items()}
    backend=loader["ensemble-backend"]
    if tuple(stamp["seeds"])!=backend.SEEDS or stamp["released_B_rule"]!=backend.RULE:
        raise ValueError("The original six-ensemble numerical policy changed")
    core=loader["geometry-core"]
    observations=loader["causal-input-validation"].CausalActionHead.observations
    reference=[]
    for signed in stamp["human_reference_weights"]:
        w=checked(signed)
        bc=core.TrajectoryHead(192)
        bc.load_state_dict(torch.load(w,weights_only=True,map_location="cpu"),strict=True)
        reference.append(bc.eval().requires_grad_(False))
    if len(reference)!=3 or len({x["sha256"] for x in stamp["human_reference_weights"]})!=3:
        raise ValueError("Exactly the originally deployed three distinct human BC heads are required")
    data={}
    for seed in backend.SEEDS:
        state=torch.load(checked(stamp["six_geometry_and_score_weights"][str(seed)]),weights_only=True,map_location="cpu")
        actor=core.ProposalHead(state["motion_templates"])
        actor.load_state_dict(state,strict=True)
        data[seed]=actor.eval().requires_grad_(False)
    original=SimpleNamespace(model=SimpleNamespace(observations=observations),
              references=reference,apply=loader["physical-readout"].apply)
    net=backend.Ensemble.__new__(backend.Ensemble)
    net.original=original
    net.core=core
    net.generators=data
    return net,backend


def load_B(asset_manifest):
    ensemble,backend=load_ensemble(asset_manifest)
    def predict(z,query,aux):
        return torch.from_numpy(ensemble.automatic(z,query,aux)[0][backend.MODES[0]])
    return predict

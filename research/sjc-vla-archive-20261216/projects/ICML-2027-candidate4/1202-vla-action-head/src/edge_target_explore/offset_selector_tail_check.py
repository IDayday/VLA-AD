"""Confirm the expanded source gate on additional held observations, without new calibration."""

import numpy as np
import torch

from anchor_explore import TASK, read, unchanged
from bc_expand import bind
from navhard_selector_fit import intervals
from offset_selector_actor import OffsetSelector, checked, choose
from offset_selector_pack import EXTERNAL
from offset_selector_train import BANK, BASE, MODES, ROOT, normalized, pack_dataset, summary

PLAN=TASK/"research/edge-navhard-offset-command-supervision-expanded.md"
AREA=ROOT/"expanded"


def prepare():
    AREA.mkdir(parents=True, exist_ok=True)
    first=ROOT/"first/source-accepted.json"
    if read(first)["source_substantive_target_eligible"]:
        raise ValueError("The original source gate already supports a target pair")
    unchanged(AREA/"tail-check-registration.json",{"first_stage":bind(first),"expansion_protocol":bind(PLAN),
              "preselected_offset_manifest":bind(EXTERNAL/"expanded/early-roster.json"),
              "one_scope_no_threshold_search":True})
    return read(AREA/"tail-check-registration.json")


@torch.inference_mode()
def predict(weights, data):
    config = read(checked(weights))
    voters = []
    for item in config["models"]:
        vote = OffsetSelector()
        vote.load_state_dict(torch.load(checked(item), weights_only=True, map_location="cpu"))
        voters.append(vote.eval().requires_grad_(False))
    mean = torch.tensor(config["features"]["mean"])
    std = torch.tensor(config["features"]["std"])
    result = []
    for key in ("natural", "moved"):
        x = normalized(data[key+"_causal"], mean, std)
        result.append(choose(torch.stack([v(x) for v in voters]).mean(0).numpy(), config["rule"]))
    return tuple(result)


def report():
    torch.set_num_threads(1)
    ready = prepare()
    source = AREA/"source-accepted.json"
    current = read(source)
    previous = pack_dataset(ROOT/"first","confirm")
    all_data = pack_dataset(AREA,"confirm")
    mask = ~np.isin(all_data["moved_source_indices"],previous["moved_source_indices"])
    if mask.sum() < .9*256 or (mask.all() or set(previous["moved_tokens"]) & set(all_data["moved_tokens"][mask])):
        raise ValueError("The held next-stage sensitivity does not match the original physical row allocation")
    result={}
    by={}
    data={k:v[mask] if k.startswith("moved") or k=="parent_idm" else v for k,v in all_data.items()}
    for name in MODES:
        config=current["learned"][name].get("policy")
        if config is None:
            continue
        a,b=predict(config,data)
        by[name]=b
        result[name]=summary(data,a,b)
    delta = None
    if all(k in by for k in MODES):
        x=np.arange(mask.sum())
        delta={k:intervals(data["moved_idm"][x,by["offset-idm"]]-data["moved_idm"][x,by[k]],data["moved_logs"]) for k in MODES[1:]}
    primary = result.get("offset-idm",{}).get("paired_fixed_commands",{}).get(BANK[BASE],{}).get("moved_IDM_difference",{})
    good = current["source_substantive_target_eligible"] and primary.get("value",0)>0
    unchanged(AREA/"expanded-confirmation.json",{"registration":ready,"expanded_actual_source":bind(source),
              "new_offset_observations":int(mask.sum()),"their_recordings":len(set(data["moved_logs"])),
              "same_source_C_recordings_as_in_first_nested_phase_possible":True,
              "new_held_rows":result,"new_correct_minus_each_matched_control":delta,"target_pair_allowed":bool(good)})
    print({k:v["moved_IDM_noEC"] for k,v in result.items()},primary,delta,good,flush=True)


if __name__=="__main__":
    import argparse
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase",choices=("prepare","report"))
    phase=cli.parse_args().phase
    (prepare if phase=="prepare" else report)()

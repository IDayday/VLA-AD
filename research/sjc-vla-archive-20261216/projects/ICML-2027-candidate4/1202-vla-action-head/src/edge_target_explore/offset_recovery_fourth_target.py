"""Export the exact two source-qualified four-command actors and run native evaluations."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from anchor_explore import TASK,read,unchanged
from bc_expand import bind
import navhard_a_search as native
from offset_recovery_fourth_actor import BANK,FourBank,RecoveryPolicy,choices,features
from offset_recovery_fourth_fit import ACTOR,MODES,ROOT

HOME=ROOT/"target-exploratory"
PLAN=TASK/"research/edge-navhard-recovery-fourth-target-exploration.md"
LOCK=HOME/"frozen.json"


def lock():
    source=ROOT/"source-four-accepted.json"
    report=read(source)
    if report["source_target_pair_supported"]:
        raise ValueError("An original source pass would use its separate registered procedure")
    expected={
        "native-offset":{"mode":"gated-recovery","estimated_shift_m":0.,"estimated_idm_gain":0.},
        "recorded-error":{"mode":"gated-recovery","estimated_shift_m":0.,"estimated_idm_gain":.25},
    }
    for name, rule in expected.items():
        result=report["learned"][name]
        confirmed=result["slices"]["confirm"]
        benefit=confirmed["same_recording_vs_each_fixed"]["moved_IDM"][BANK[2]]
        if (result["frozen_readout"]!=rule or not confirmed["natural_meets_budget"]
                or benefit["value"]<=0 or benefit["ci95"][0]<=0):
            raise ValueError("This one exploration requires the same two frozen positive exact source arms")
    fixed={k:report["learned"][k]["policy"] for k in MODES}
    for item in fixed.values():
        if bind(TASK/item["path"])!=item:
            raise ValueError("Source confirmed causal policy changed")
    HOME.mkdir(parents=True,exist_ok=True)
    unchanged(LOCK,{"accepted_source":bind(source),"same_source_confirmed_actors":fixed,"source_plugin":bind(ACTOR),
                    "exploratory_target_plan":bind(PLAN),"original_source_superiority_gate_failed":True,
                    "rules_from_source_Design_only":expected,
                    "old_full_navhard":read(native.LOCK)["old_full_navhard"],
                    "four_bank":list(BANK),"no_new_target_threshold_or_training":True})
    return read(LOCK)


@torch.inference_mode()
def predict(current):
    split,rows,engineering=current
    torch.set_num_threads(1)
    m,_,history=native.inputs(split)
    recorded=read(LOCK)["same_source_confirmed_actors"]
    parent=read(TASK/recorded[MODES[0]]["path"])
    bank=FourBank(parent)
    actors={name:RecoveryPolicy(TASK/ref["path"],bank=bank) for name,ref in recorded.items()}
    trajectories={name:np.full((len(rows),8,3),np.nan,np.float32) for name in actors}
    selected={name:np.full(len(rows),-1,dtype=np.int64) for name in actors}
    for offset in range(0,len(rows),24):
        ids=rows[offset:offset+24]
        observed=m.gather(ids)
        aux=torch.from_numpy(np.array(history[ids],copy=True))
        for i in range(len(ids)):
            z=observed["z"][i:i+1]
            q=observed["query"][i:i+1]
            h=aux[i:i+1]
            exact=bank(z,q,h)
            causal=features(z,exact,h)
            for name,actor in actors.items():
                action=choices(actor.evidence(causal),actor.rule)[0]
                if engineering and offset+i<8 and not np.array_equal(exact[0,action].view(np.uint32),actor(z,q,h).numpy()[0].view(np.uint32)):
                    raise ValueError("The full broadcast worker altered the signed online action")
                trajectories[name][offset+i]=exact[0,action]
                selected[name][offset+i]=action
    return rows,trajectories,selected


def export(split):
    registration=lock()
    m,tokens,_=native.inputs(split)
    root=HOME/split
    root.mkdir(parents=True,exist_ok=True)
    groups=m.coordinates[:,0]
    partitions=[np.flatnonzero(np.isin(groups,part)) for part in np.array_split(np.unique(groups),10)]
    parts=[(split,selectors,i==0) for i,selectors in enumerate(partitions) if len(selectors)]
    forecasts={name:np.full((len(tokens),8,3),np.nan,np.float32) for name in MODES}
    coverage={name:np.full(len(tokens),-1,np.int64) for name in MODES}
    with ProcessPoolExecutor(max_workers=len(parts),mp_context=multiprocessing.get_context("spawn")) as workers:
        for ids,predicted,choices_by_arm in workers.map(predict,parts):
            for k in MODES:
                forecasts[k][ids]=predicted[k]
                coverage[k][ids]=choices_by_arm[k]
    legacy=native.LEADER
    original=read(native.ROOT/split/"exports.json")["unique"][legacy]
    files={legacy:original}
    aliases={legacy:legacy}
    for k,actions in forecasts.items():
        if not np.isfinite(actions).all() or (coverage[k]<0).any():
            raise ValueError("Missing requests in the real official cohort")
        equivalent=next((a for a in files if a in forecasts and np.array_equal(
                        actions.view(np.uint32),forecasts[a].view(np.uint32))),None)
        if equivalent is None:
            file=root/(k+".json")
            unchanged(file,dict(zip(tokens.tolist(),actions.tolist(),strict=True)))
            files[k]=bind(file)
        aliases[k]=equivalent or k
    unchanged(root/"exports.json",{"registration":bind(LOCK),"rows":len(tokens),"unique":files,"aliases":aliases,
              "actor_single_frame_path":True,"source_frozen_actor_count":len(registration["same_source_confirmed_actors"]),
              "full_request_actual_commands":{k:dict(zip(BANK,np.bincount(v,minlength=4).tolist(),strict=True)) for k,v in coverage.items()},
              "causal_features":m.plan_sha,"no_eval_cohort_used_for_routing":True})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=("prepare","export","score","report"))
    p.add_argument("--split",choices=("TEST","NAVHARD"))
    a=p.parse_args()
    if a.phase=="prepare":
        lock()
    elif a.phase=="export":
        export(a.split)
    else:
        with patch.multiple(native,ROOT=HOME,LOCK=LOCK):
            native.evaluate(a.split) if a.phase=="score" else native.report()

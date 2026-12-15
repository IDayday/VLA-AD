"""Freeze and measure the six-head score-only factorial on genuine source observations."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
from pathlib import Path

import numpy as np
import torch

from anchor_explore import OLD,TASK,read,unchanged
from bc_expand import array,atomic_file,bind,mapper
from navhard_anchor_factorial_actor import Factorial
from navhard_selector_fit import intervals
from navhard_two_scorer_actor import GRID,NAMES,RULES,ScorerFactorial

ROOT=OLD/"navhard-two-scorer-factorial"
PLAN=TASK/"research/edge-navhard-two-scorer-factorial.md"
ACTOR=Path(__file__).with_name("navhard_two_scorer_actor.py")
LOCK=ROOT/"frozen.json"
ALT="runtime/edge-proposal-transfer/full/trained/sft-g2"
ROLES=("B","C")
N=128
CONTROL={"bc08":"e80-d000","half04":"e40-d050"}


def prepare():
    previous=OLD/"navhard-six-drivor/frozen.json"
    registry=read(previous)
    source={k:{m:registry["source_roles"][k][m][:N] for m in ("sessions","tokens")} for k in ROLES}
    if (len(set(source["B"]["tokens"]))!=N or len(set(source["C"]["tokens"]))!=N
            or set(source["B"]["sessions"])&set(source["C"]["sessions"])):
        raise ValueError("The earlier source B/C partitions should be independent")
    old=OLD/"navhard-six-anchor-factorial/accepted.json"
    binding=read(old)
    control={k:binding["native_forecasts_by_rule"][v] for k,v in CONTROL.items()}
    weights={str(seed):bind(TASK/ALT/f"winner-{seed}/weights.pt") for seed in (271011,271012)}
    released=read(TASK/registry["assets"]["ensemble_config"]["path"])
    whole=read(TASK/released["freeze"])
    if (weights["271012"]["sha256"]!=whole["generators"]["271012"]["generator"]["weights"]
            or whole["generators"]["271012"]["scorer"]["weights"]==weights["271012"]["sha256"]):
        raise ValueError("Need the original distinct soft score layer at the same generator seed")
    registration={"plan":bind(PLAN),"source_registry":bind(previous),"actor":bind(ACTOR),"original_assets":registry["assets"],
                  "original_soft_scores":weights,"native_prior_default":bind(old),"native_default_receipts":control,
                  "menu":list(NAMES),"score_only_binary_factorial":{n:list(p) for n,p in GRID.items()},"source_panel":source,
                  "meaningful_whole_move_m":.1,"meaningful_min_each_source_role":8,
                  "full_stage_frozen_NavHard_and_v1_only_after_physical_source_check":True}
    unchanged(LOCK,registration)
    for k in NAMES:
        unchanged(ROOT/"policies"/(k+".json"),{"name":k,"frozen":bind(LOCK),"exact_actor":bind(ACTOR)})
    return registration


def smoke():
    auth=prepare()
    torch.set_num_threads(1)
    current=ScorerFactorial(auth)
    original=Factorial(auth["original_assets"])
    original_soft={}
    for seed,checkpoint in auth["original_soft_scores"].items():
        state=torch.load(TASK/checkpoint["path"],weights_only=True,map_location="cpu")
        separate=current.net.core.ProposalHead(state["motion_templates"])
        separate.load_state_dict(state,strict=True)
        original_soft[int(seed)]=separate.eval().requires_grad_(False)
    with np.load(TASK/"delivery/edge-g2-94-92/example-features.npz",allow_pickle=False) as f:
        z,q,h=[torch.from_numpy(f[k]) for k in ("z","query","aux")]
        tokens=f["tokens"].tolist()
    at=[]
    with torch.inference_mode():
        for i,token in enumerate(tokens):
            inputs=(z[i:i+1],q[i:i+1],h[i:i+1])
            a,slots=current(*inputs)
            chosen=original(*inputs)
            hidden=current.net.original.model.observations(*inputs)
            for seed,standalone in original_soft.items():
                geometry,two_scores=current.both(seed,current.net.generators[seed],hidden)
                alternative_pose,alternative_scores=standalone(*hidden)
                if not (np.array_equal(geometry.view(np.uint32),alternative_pose.numpy().view(np.uint32))
                        and np.array_equal(two_scores[1].view(np.uint32),alternative_scores.sigmoid().numpy().view(np.uint32))):
                    raise ValueError("An independently reloaded full soft checkpoint changed geometry or produced different logits")
            for key,n in CONTROL.items():
                if not np.array_equal(a[key+"-00"].view(np.uint32),chosen[n].view(np.uint32)):
                    raise ValueError("Default six-head candidate and pose changed in the proposed scoring instrumentation")
            at.append({k:np.linalg.norm(p[0,:,:2]-a[k.split("-")[0]+"-00"][0,:,:2],axis=-1).max().item() for k,p in a.items()})
    unchanged(ROOT/"engineering.json",{"lock":bind(LOCK),"verified_true_causal_rows":len(tokens),"two_default_paths_bitwise":2*len(tokens),
                        "geometry_parameters_per_changed_scorer":{str(k):v for k,v in current.nonvalue_counts.items()},
                        "shared_physical_proposals_only_one_eval_per_input":True,"actual_command_delta_m_max_by_variant":{k:max(x[k] for x in at) for k in NAMES}})
    unchanged(ROOT/"independent-physical-proposals.json",{"lock":bind(LOCK),"calibrated_and_soft_checkpoint_pose_bitwise":True,
                        "standalone_score_against_score_only_value_bitwise":True,
                        "heads_checked":len(original_soft),"raw_causal_frames":len(tokens),"proposals_each":64,
                        "total_physical_candidates_matched":len(original_soft)*len(tokens)*64})


@torch.inference_mode()
def evaluate_source(args):
    cohort,raw_indices=args
    torch.set_num_threads(1)
    m=mapper(cohort)
    tail=array(cohort,"aux")
    net=ScorerFactorial(read(LOCK))
    output=np.empty((len(raw_indices),len(NAMES),8,3),np.float32)
    choices=np.empty((len(raw_indices),len(NAMES),6),np.int64)
    for start in range(0,len(raw_indices),24):
        cells=raw_indices[start:start+24]
        f=m.gather(cells)
        base=torch.from_numpy(np.array(tail[cells],copy=True))
        for j in range(len(cells)):
            a,b=net(f["z"][j:j+1],f["query"][j:j+1],base[j:j+1])
            output[start+j]=np.stack([a[k][0] for k in NAMES])
            choices[start+j]=np.stack([b[k][0] for k in NAMES])
    return output,choices


def export(role):
    q=prepare()
    group=q["source_panel"][role]
    m=mapper("TRAIN")
    index={t:k for k,t in enumerate(m.tokens)}
    order=np.asarray([index[x] for x in group["tokens"]])
    args=[("TRAIN",v) for v in np.array_split(order,6)]
    with ProcessPoolExecutor(max_workers=6,mp_context=multiprocessing.get_context("spawn")) as workers:
        returns=list(workers.map(evaluate_source,args))
    poses=np.concatenate([x[0] for x in returns])
    slots=np.concatenate([x[1] for x in returns])
    candidate=np.broadcast_to(np.arange(len(NAMES),dtype=np.int64),poses.shape[:2]).copy()
    root=ROOT/role
    root.mkdir(parents=True,exist_ok=True)
    file=root/"commands.npz"
    atomic_file(file,lambda f:np.savez(f,poses=poses,tokens=group["tokens"],candidate_ids=candidate,slots=slots,names=NAMES,
                                            recordings=group["sessions"]))
    unchanged(root/"commands.json",{"commands":bind(file),"contract":bind(LOCK),"exact_source_count":len(order),
                              "feature_plan":m.plan_sha,"one_actual_geometry_bank_per_head":True})


def report():
    settings=prepare()
    result={}
    for role in ROLES:
        root=ROOT/role
        summary=read(root/"native-accepted.json")
        if summary["forecast"]!=bind(root/"commands.json"):
            raise ValueError("Source official outcomes use a different actual command bank")
        with np.load(root/"commands.npz",allow_pickle=False) as controls, np.load(TASK/summary["scores"]["path"],allow_pickle=False) as values:
            if (summary["scores"]!=bind(TASK/summary["scores"]["path"]) or len(values["tokens"])!=N
                    or not np.array_equal(controls["tokens"],values["tokens"])):
                raise ValueError("Source affected selected complete plans are not aligned")
            sessions=controls["recordings"]
            output={}
            for i,name in enumerate(NAMES):
                default=NAMES.index(name.split("-")[0]+"-00")
                p=controls["poses"]
                actual=np.linalg.norm((p[:,i]-p[:,default])[...,:2],axis=2).max(1)
                s=controls["slots"]
                raw=values["idm"]
                stable=np.isfinite(raw[:,i])&np.isfinite(raw[:,default])
                output[name]={"whole_plan_changes_gt_point1_m":int((actual>.1).sum()),
                              "member_slot_change_counts":[int(x) for x in (s[:,i]!=s[:,default]).sum(0)],
                              "average_max_point_difference_m":float(actual.mean()),
                              "v1":float(values["v1"][:,i].mean()),
                              "v1_delta_from_default":intervals(values["v1"][:,i]-values["v1"][:,default],sessions),
                              "IDM_noEC":float(raw[stable,i].mean()),"IDM_valid":int(stable.sum()),
                              "IDM_delta_from_default":intervals(raw[stable,i]-raw[stable,default],sessions[stable])}
            result[role]={"scenes":len(sessions),"recordings":len(set(sessions)),"policy":output,"native":bind(root/"native-accepted.json")}
    meaningful=[k for k in NAMES if all(result[r]["policy"][k]["whole_plan_changes_gt_point1_m"]>=8 for r in ROLES)]
    unchanged(ROOT/"source-accepted.json",{"frozen":bind(LOCK),"panels":result,"nontrivial_changes":meaningful,
                  "advance_complete_registered_target_factorial":bool(meaningful),"unchanged_geometry_score_layer_effect_only":True})
    print(meaningful,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=("prepare","smoke","export","report"))
    p.add_argument("--role",choices=ROLES)
    a=p.parse_args()
    if a.phase=="export":
        export(a.role)
    else:
        {"prepare":prepare,"smoke":smoke,"report":report}[a.phase]()

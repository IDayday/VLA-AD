"""Compare matched four-command causal readouts with measured or recorded supervision."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn

from anchor_explore import TASK, read, unchanged
from bc_expand import atomic_file, bind
from navhard_selector_fit import intervals
from offset_recovery_fourth_actor import ALTERNATIVES, BANK, BASE, RecoveryHead, append_recovery, choices
from offset_recovery_fourth_source import CHECKPOINT, LOCK, PLAN, ROOT, register
from offset_selector_pack import EXTERNAL, certified
from offset_selector_train import MARGINS, ROOT as PREVIOUS, ROLES, SHIFTS, normalized, pack_dataset

MODES = ("native-offset","recorded-error")
SEEDS = (271871,271872,271873)
STEPS = 192
BATCH = 24
ACTOR = Path(__file__).with_name("offset_recovery_fourth_actor.py")


def freeze():
    register()
    settings={"study":bind(LOCK),"actor":bind(ACTOR),"training":bind(Path(__file__)),
              "shared_training_seeds":list(SEEDS),"steps":STEPS,"equal_natural_and_shifted_batch_sizes":BATCH,
              "same_width":64,"conditions":list(MODES),"estimated_shift_grid":list(SHIFTS),"gain_grid":list(MARGINS),
              "max_natural_v1_drop":.55,"absolute_natural_v1_minimum":94.,"max_natural_Idm_drop":.35,
              "teacher_advantage_C_at_least":.15,"minimum_point_recovery_gain_over_ordinary":.25,
              "lower_bound_recovery_C":-.35,"minimum_severe_error_delta":3.,
              "deploy_uses_neither_recording_context_nor_future":True}
    unchanged(ROOT/"fit-frozen.json",settings)
    return settings


def pack(role):
    freeze()
    home=ROOT/role
    original=pack_dataset(PREVIOUS/"first",role)
    f=home/"natural-fourth-scored.json"
    score=read(f)
    with np.load(certified(score["scores"]),allow_pickle=False) as native:
        natural={k:native[k].copy() for k in ("tokens","v1","idm","issued")}
    if not np.array_equal(natural["tokens"],original["natural_tokens"]):
        raise ValueError("Different complete naturally occurring source observations")
    fourth=EXTERNAL/"expanded"/role/"early/recovery-fourth/complete.json"
    receipt=read(fourth)
    if receipt["observation_axes"]!=["clean","moved"]:
        raise ValueError("Need a genuine shifted source camera/pose pair")
    with np.load(certified(receipt["data"]),allow_pickle=False) as offset:
        if tuple(offset["command_keys"])!=BANK:
            raise ValueError("The native fourth recovery labels use different actual commands")
        mapping={i:j for j,i in enumerate(offset["source_index"])}
        order=np.asarray([mapping[i] for i in original["moved_source_indices"]])
        retained=offset["available"][order]
        proposals=offset["actual_se2"][order,1]
        responses=offset["labels"][order]
        metric=offset["metric_names"].tolist()
    expected_n={"fit":512,"design":256,"confirm":256}[role]
    if retained.sum()<.90*expected_n:
        raise ValueError("The recorded recovery scorer did not keep enough true paired source observations")
    if (not np.array_equal(proposals[retained,:3].view(np.uint32),original["moved_commands"][retained].view(np.uint32))
            or not np.array_equal(100*responses[retained,:3,metric.index("source_Diagnostic_noEC")],original["moved_idm"][retained])):
        raise ValueError("The old three source action arms changed in the four-candidate comparison")
    indices=original["moved_source_indices"][retained]
    capture=TASK/"runtime/edge-source-recovery/captures"/role
    gt=certified({"path":str((capture/"gt.npy").relative_to(TASK)),
                  "sha256":read(capture/"complete.json")["files"]["gt"]})
    demo=np.load(gt,allow_pickle=False,mmap_mode="r")[indices,1]
    commands=proposals[retained]
    yaw=commands[...,2]-demo[:,None,:,2]
    distances=np.linalg.norm(commands[...,:2]-demo[:,None,:,:2],axis=-1)
    recorded=(-2.*(distances.mean(2)+.25*distances[:,:,-1]+.5*np.abs(np.arctan2(np.sin(yaw),np.cos(yaw))).mean(2)))
    moved=responses[retained]
    a=append_recovery(torch.from_numpy(original["natural_causal"]),natural["issued"]).numpy()
    b=append_recovery(torch.from_numpy(original["moved_causal"][retained]),commands[:,3]).numpy()
    arguments={
        "natural_causal":a,"natural_v1":np.column_stack((original["natural_v1"],natural["v1"])),
        "natural_idm":np.column_stack((original["natural_idm"],natural["idm"])),
        "natural_commands":np.concatenate((original["natural_commands"],natural["issued"][:,None]),axis=1),
        "natural_log":original["natural_logs"],"natural_tokens":original["natural_tokens"],
        "moved_causal":b,"moved_idm":100*moved[:,:,metric.index("source_Diagnostic_noEC")],
        "moved_safety":moved[:,:,[metric.index(k) for k in ("no_at_fault_collisions","drivable_area_compliance","time_to_collision_within_bound")]],
        "moved_commands":commands,"moved_log":original["moved_logs"][retained],
        "moved_tokens":original["moved_tokens"][retained],"moved_shift":original["moved_shift_m"][retained],
        "moved_recorded":recorded,
    }
    file=home/"complete-four-causality.npz"
    atomic_file(file,lambda h:np.savez(h,**arguments))
    unchanged(home/"four-source-pack.json",{"arrays":bind(file),"actual_fourth_shift_response":bind(fourth),
              "verified_original_three":bind(PREVIOUS/"first"/role/"inputs.json"),
              "true_natural_fourth":bind(f),"true_offset_demonstration":bind(gt),
              "complete_natural":len(a),"moved_true_action_coverage":len(b),
              "no_target_labels_or_features":True})
    print(role,len(a),len(b),flush=True)


def relative(data):
    return (data[:,ALTERNATIVES]-data[:,[BASE]]).astype(np.float32)/5


def buffers(role):
    proof=read(ROOT/role/"four-source-pack.json")
    with np.load(certified(proof["arrays"]),allow_pickle=False) as data:
        return {k:data[k].copy() for k in data.files}


def train(table,mean,std,mode):
    source=table["fit"]
    native=np.isfinite(source["natural_idm"]).all(1)
    current=normalized(source["natural_causal"][native],mean,std)
    offset=normalized(source["moved_causal"],mean,std)
    used=(source["natural_idm"][native],source["moved_idm"]) if mode=="native-offset" else (
        source["natural_v1"][native],source["moved_recorded"])
    a,b=(torch.from_numpy(relative(x)) for x in used)
    shift=torch.from_numpy(np.log1p(source["moved_shift"]))
    fitness=nn.SmoothL1Loss(beta=.5,reduction="none")
    fitted={}
    for seed in SEEDS:
        torch.manual_seed(seed)
        net=RecoveryHead()
        optimizer=torch.optim.AdamW(net.parameters(),lr=.0015,weight_decay=.01)
        selector=np.random.default_rng(seed)
        for _ in range(STEPS):
            i=selector.choice(len(a),BATCH,replace=False)
            j=selector.choice(len(b),BATCH,replace=False)
            x=torch.cat((current[i],offset[j]))
            y=torch.cat((a[i],b[j]))
            flags=torch.cat((torch.zeros(BATCH),shift[j]))
            actual=net(x)
            weight=1+2*(y.abs().max(1).values>=.4).float()
            loss=(fitness(actual[:,:3],y).mean(1)*weight).mean()+.25*fitness(actual[:,3],flags).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        fitted[seed]=net.eval().requires_grad_(False)
    return fitted


@torch.inference_mode()
def estimates(voters, side,mean,std):
    x=normalized(side,mean,std)
    return torch.stack([m(x) for m in voters.values()]).mean(0).numpy()


def eval_action(data,picked):
    natural,offset=picked
    i,j=np.arange(len(natural)),np.arange(len(offset))
    a,b,c=data["natural_v1"],data["natural_idm"],data["moved_idm"]
    return a[i,natural],b[i,natural],c[j,offset]


def qualifies(data,v1,idm):
    valid=np.isfinite(data["natural_idm"]).all(1)
    return (float(v1.mean())>=94. and float((v1-data["natural_v1"][:,BASE]).mean())>=-.55
            and float((idm[valid]-data["natural_idm"][valid,BASE]).mean())>=-.35)


def candidates():
    for radius in SHIFTS:
        for margin in MARGINS:
            yield {"mode":"gated-recovery","estimated_shift_m":radius,"estimated_idm_gain":margin}
    yield {"mode":"fallback"}


def calibrate(table,states):
    possible,trials=[],[]
    for rule in candidates():
        chosen=[choices(x,rule) for x in states]
        v1,idm,current=eval_action(table,chosen)
        ok=qualifies(table,v1,idm)
        x={"rule":rule,"v1":float(v1.mean()),"moved_IDM":float(current.mean()),
           "natural_fourth":int((chosen[0]==3).sum()),"moved_fourth":int((chosen[1]==3).sum()),"meets_natural":ok}
        trials.append(x)
        if ok:
            possible.append((x["moved_IDM"],x["v1"],-x["natural_fourth"],-len(trials),rule))
    return (max(possible)[-1] if possible else None),trials


def field_counts(pick,commands):
    chosen=commands[np.arange(len(pick)),pick].view(np.uint32)
    baseline=commands[:,BASE].view(np.uint32)
    return {"observations":len(pick),"changed_whole_command":int(np.any(chosen!=baseline,axis=(1,2)).sum()),
            "each":dict(zip(BANK,np.bincount(pick,minlength=4).tolist(),strict=True))}


def compare(table,estimates_by_side,rule):
    natural,moved=[choices(s,rule) for s in estimates_by_side]
    without=choices(estimates_by_side[1],rule,allow_recovery=False)
    v1,idm,reaction=eval_action(table,(natural,moved))
    reference=table["moved_idm"]
    rows=np.arange(len(moved))
    difference_fourth=reference[:,3]-reference[:,:3].max(1)
    actual_gain=reaction-reference[rows,without]
    useful=difference_fourth>=3.
    selected=moved==3
    both=table["moved_safety"]
    native_failures=both[rows,moved]<1.
    reference_failures=both[rows,without]<1.
    worsens=native_failures&(~reference_failures)
    valid=np.isfinite(table["natural_idm"]).all(1)
    result={
        "natural_v1":float(v1.mean()),"natural_IDM":float(idm[valid].mean()),"moved_IDM":float(reaction.mean()),
        "natural_meets_budget":qualifies(table,v1,idm),
        "same_recording_vs_each_fixed":{"moved_IDM":{n:intervals(reaction-reference[:,i],table["moved_log"]) for i,n in enumerate(BANK)},
                                        "natural_v1":{n:intervals(v1-table["natural_v1"][:,i],table["natural_log"]) for i,n in enumerate(BANK)}},
        "natural_actions":field_counts(natural,table["natural_commands"]),
        "offset_actions":field_counts(moved,table["moved_commands"]),
        "moved_fourth_opportunity":int(useful.sum()),"moved_fourth_opportunity_missed":int((useful&~selected).sum()),
        "fourth_chosen_worse_than_disabled_fourth_at_least_3":int((selected&(actual_gain<=-3.)).sum()),
        "fourth_new_native_NC_DAC_TTC_failures":np.sum(worsens&selected[:,None],axis=0).tolist(),
        "executed_policy_minus_same_policy_with_fourth_disabled":intervals(actual_gain,table["moved_log"]),
        "additional_fourth_oracle_not_deployed":intervals(np.maximum(difference_fourth,0),table["moved_log"]),
    }
    return result,reaction


def fit():
    torch.set_num_threads(1)
    freeze()
    table={role:buffers(role) for role in ROLES}
    recordings=[set(np.concatenate((x["natural_log"],x["moved_log"]))) for x in table.values()]
    if any(a&b for i,a in enumerate(recordings) for b in recordings[i+1:]):
        raise ValueError("Source recording overlap between fit, design and confirmation")
    x=torch.from_numpy(np.concatenate([table["fit"][n+"_causal"] for n in ("natural","moved")]))
    mean,std=x.mean(0),x.std(0,unbiased=False).clamp(min=1e-3)
    base=read(LOCK)
    stats,actual={},{}
    for mode in MODES:
        voters=train(table,mean,std,mode)
        states={role:[estimates(voters,data[side+"_causal"],mean,std) for side in ("natural","moved")]
                for role,data in table.items()}
        rule,trials=calibrate(table["design"],states["design"])
        stats[mode]={"source_design_all_attempts":trials,"frozen_readout":rule}
        if rule is None:
            continue
        home=ROOT/"policies"/mode
        home.mkdir(parents=True,exist_ok=True)
        saved=[]
        for seed,m in voters.items():
            weight=home/f"{seed}.pt"
            atomic_file(weight,lambda f:torch.save(m.state_dict(),f))
            saved.append(bind(weight))
        policy=home/"policy.json"
        unchanged(policy,{"bank":list(BANK),"committee":base["committee"],"committee_program":base["committee_program"],
                          "recovery":base["recovery"],"weights":saved,"actor":bind(ACTOR),"rule":rule,
                          "features":{"mean":mean.tolist(),"std":std.tolist()},"study":bind(ROOT/"fit-frozen.json")})
        stats[mode]["policy"]=bind(policy)
        stats[mode]["slices"]={}
        for role in ROLES:
            numbers,quality=compare(table[role],states[role],rule)
            stats[mode]["slices"][role]=numbers
            if role=="confirm":
                actual[mode]=quality
    pair=None
    good=False
    if all(k in actual for k in MODES):
        pair=intervals(actual[MODES[0]]-actual[MODES[1]],table["confirm"]["moved_log"])
        source=stats[MODES[0]]["slices"]["confirm"]
        only=source["same_recording_vs_each_fixed"]["moved_IDM"][BANK[BASE]]
        good=(source["natural_meets_budget"] and only["value"]>=.25 and only["ci95"][0]>=-.35
              and pair["value"]>=.15 and source["offset_actions"]["each"][BANK[3]]>0)
    unchanged(ROOT/"source-four-accepted.json",{"contract":bind(ROOT/"fit-frozen.json"),"anchors":bind(LOCK),
              "source_labels":{k:bind(ROOT/k/"four-source-pack.json") for k in ROLES},"learned":stats,
              "native_minus_recorded_confirm_reactive":pair,"source_target_pair_supported":bool(good)})
    print({k:data["frozen_readout"] for k,data in stats.items()},pair,good,flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase",choices=("prepare","pack","fit"))
    cli.add_argument("--role",choices=ROLES)
    a=cli.parse_args()
    if a.phase=="pack":
        pack(a.role)
    else:
        (freeze if a.phase=="prepare" else fit)()

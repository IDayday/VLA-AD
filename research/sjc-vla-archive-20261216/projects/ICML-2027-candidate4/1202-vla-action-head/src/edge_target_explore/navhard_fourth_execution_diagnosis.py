"""Attribute the already executed NavHard four-command results by official stages."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from anchor_explore import TASK,digest,read,unchanged
from bc_expand import atomic_file,bind
import navhard_a_search as current
from navhard_selector_fit import intervals
from offset_recovery_fourth_actor import BANK
from offset_recovery_fourth_target import HOME,MODES,predict

ROOT=HOME/"execution-diagnosis"
INPUT=HOME/"fixed-paired.json"
BASE="six-hard-mean"
OTHER="v1-e25-a17"
EC="two_frame_extended_comfort"
GATES=("no_at_fault_collisions","drivable_area_compliance","driving_direction_compliance","traffic_light_compliance")
WEIGHTED=("ego_progress","time_to_collision_within_bound","lane_keeping","history_comfort",EC)
FIELDS=(*GATES,*WEIGHTED,"score","score_excluding_EC")
STAGES=("combined","stage1","stage2")
PRIOR_SCORER=TASK.parents[1]/"ReCogDrive/1102-navsim_v2_epdms_evaluation/vendor/navsim_v2/navsim/planning/script/config/pdm_scoring/scorer/pdm_scorer.yaml"


def choices():
    ROOT.mkdir(parents=True,exist_ok=True)
    original=read(HOME/"NAVHARD/exports.json")
    m,tokens,_=current.inputs("NAVHARD")
    groups=m.coordinates[:,0]
    partitions=[np.flatnonzero(np.isin(groups,part)) for part in np.array_split(np.unique(groups),10)]
    source=read(INPUT)
    data={n:np.empty((len(tokens),8,3),np.float32) for n in MODES}
    codes={n:np.full(len(tokens),-1,np.int64) for n in MODES}
    with ProcessPoolExecutor(max_workers=10,mp_context=multiprocessing.get_context("spawn")) as workers:
        for index,paths,chosen in workers.map(predict,[("NAVHARD",s,False) for s in partitions if len(s)]):
            for n in MODES:
                data[n][index]=paths[n]
                codes[n][index]=chosen[n]
    for n,key in original["aliases"].items():
        if n not in MODES:
            continue
        r=original["unique"][key]
        path=TASK/r["path"]
        before=read(path)
        expected=np.asarray([before[t] for t in tokens],np.float32)
        if not np.array_equal(data[n].view(np.uint32),expected.view(np.uint32)) or bind(path)!=r:
            raise ValueError("The exact replayed slot did not reproduce the original physically evaluated command")
        aggregate=source["actual_evaluations"][n]["NavHard_forecast_sha256"]
        counted=original["full_request_actual_commands"][n]
        if r["sha256"]!=aggregate or counted!=dict(zip(BANK,np.bincount(codes[n],minlength=4).tolist(),strict=True)):
            raise ValueError("Incorrect physical command coverage in this factual diagnosis")
    out=ROOT/"choices.npz"
    atomic_file(out,lambda f:np.savez(f,tokens=tokens,**codes))
    unchanged(ROOT/"choices.json",{"choices":bind(out),"same_5912_actual_trajectories":bind(HOME/"NAVHARD/exports.json"),
              "actor_forecast_bitwise_replay":True,"contains_unchanged_original_dispatch_index":True})
    print("exact command replay",len(tokens),flush=True)


def read_native(name,entry,alias):
    metadata=TASK/entry["NavHard_receipt"]["path"]
    if bind(metadata)!=entry["NavHard_receipt"]:
        raise ValueError("Native prior scorecard changed")
    r=read(metadata)
    if r["predictions"][alias]["sha256"]!=entry["NavHard_forecast_sha256"] or r["scenes"]!=5912 or r["groups"]!=225:
        raise ValueError("Unexpected native score cohort")
    native=metadata.parent/alias/"per-scene.csv.gz"
    if r["models"][alias]["files_sha256"][native.name]!=digest(native):
        raise ValueError("Changed actual per-request native matrix")
    return pd.read_csv(native,dtype={"token":str}).set_index("token"),bind(native)


def stage_views(values,weights,groups):
    g1=np.stack([values[index] for index,_ in groups])
    g2=np.stack([np.asarray([np.average(values[s],weights=weights[s],axis=0) for s in pairs]) for _,pairs in groups])
    return np.stack((np.mean(g1*g2,axis=1),g1.mean(1),g2.mean(1)),axis=1)


def per_switch(stage, packet, switched, reference_delta, separate):
    w=packet["weight"]
    score=packet["score"]
    secondary=packet["score_excluding_EC"]
    ec=packet[EC]
    keep=packet[["no_at_fault_collisions","drivable_area_compliance","ego_progress","time_to_collision_within_bound"]]
    def estimate(pairs,subset):
        original=np.array([k for row in pairs[subset] for k in row],dtype=np.int64)
        if not len(original):
            return {"pairs":0}
        weights=w.iloc[original] if separate else np.ones(len(original))
        if float(np.sum(weights))<=0:
            return {"pairs":int(subset.sum()),"native_weight_sum":0.}
        return {"pairs":int(subset.sum()),"actual_arm_score":float(np.average(score.iloc[original],weights=weights))*100,
                "actual_arm_noEC":float(np.average(secondary.iloc[original],weights=weights))*100,
                "EC_criterion":float(np.average(ec.iloc[original],weights=weights))*100,
                "factual_per_request_score_difference_vs_hard":float(np.average(reference_delta.iloc[original],weights=weights))*100,
                "unchanged_policy_weighted_NC_DAC_progress_TTC":(np.average(keep.iloc[original],weights=weights,axis=0)*100).tolist()}
    return {"stage":stage,"changed":estimate(switched[0],switched[1]),"same":estimate(switched[0],~switched[1])}


def report():
    from official import BINDING,HARD_MAPPING,load_cohort,load_mapping
    worlds=load_cohort(BINDING.read_bytes(),"NAVHARD")
    mapping=load_mapping(HARD_MAPPING.read_bytes(),worlds,worlds)
    authority=read(INPUT)
    arms=(*MODES,OTHER,BASE)
    names=read(HOME/"NAVHARD/exports.json")["aliases"]
    idx=read(ROOT/"choices.json")
    paths=TASK/idx["choices"]["path"]
    if bind(paths)!=idx["choices"]:
        raise ValueError("Wrong exact actor code replay")
    with np.load(paths,allow_pickle=False) as data:
        tokens=data["tokens"].tolist()
        menu={name:data[name].copy() for name in MODES}
    catalogue={v:i for i,v in enumerate(tokens)}
    if len(catalogue)!=5912 or set(catalogue)!=set(worlds):
        raise ValueError("Wrong actual NavHard request order")
    frozen=yaml.safe_load(PRIOR_SCORER.read_text())["config"]
    w=np.asarray([frozen[k] for k in ("progress_weight","ttc_weight","lane_keeping_weight","history_comfort_weight","two_frame_extended_comfort_weight")])
    pack={}
    evidence={}
    stages={}
    checks={}
    groups=[(np.asarray([catalogue[a] for a in first]),tuple(np.asarray([catalogue[a] for a in vec]) for vec in zip(*second,strict=True)))
            for first,second in mapping.items()]
    first=np.asarray([x[0] for x in groups])
    second=np.concatenate([np.stack(x[1],axis=1) for x in groups],axis=0)
    recording=None
    for n in arms:
        row=authority["actual_evaluations"][n]
        whole,stamp=read_native(n,row,names.get(n,n))
        whole=whole.loc[tokens].copy()
        gates=whole[list(GATES)].to_numpy().prod(1)
        factors=whole[list(WEIGHTED)].to_numpy()
        verified=gates*(factors@w)/w.sum()
        residual=float(np.max(np.abs(verified-whole.score.to_numpy())))
        if residual>1e-11:
            raise ValueError("Original scoring formula did not recover every factual native request")
        whole["score_excluding_EC"]=gates*(factors[:,:-1]@w[:-1])/w[:-1].sum()
        views=stage_views(whole[list(FIELDS)].to_numpy(),whole.weight.to_numpy(),groups)*100
        mean=views[:,:,FIELDS.index("score")].mean(0)
        basis=row["NavHard"]
        if not np.allclose(mean,[basis["value"],basis["stage1"],basis["stage2"]],rtol=0,atol=1e-8):
            raise ValueError("Removing EC diagnosis must recover full native grouping before intervention")
        logs=np.asarray([whole.iloc[a[0]].log_name.rsplit("_",2)[0] for a,_ in groups])
        if recording is not None and not np.array_equal(recording,logs):
            raise ValueError("Mismatched native recording groups")
        recording=logs
        pack[n]=whole
        evidence[n]=stamp
        stages[n]=views
        checks[n]=residual
    compare={}
    for a,b in ((a,b) for a in MODES for b in (BASE,OTHER)):
        gap=stages[a]-stages[b]
        point_idx=FIELDS.index("score")
        without_idx=FIELDS.index("score_excluding_EC")
        compare[a+" minus "+b]={n:{field:intervals(gap[:,s,i],recording) for i,field in enumerate(FIELDS)}
                                for s,n in enumerate(STAGES)}
        compare[a+" minus "+b]["EC_arithmetic_difference_in_pairwise_gap"]={
            n:intervals(gap[:,s,point_idx]-gap[:,s,without_idx],recording) for s,n in enumerate(STAGES)}
    chosen={}
    for n in MODES:
        arm=menu[n]
        delta=pack[n].score-pack[BASE].score
        chosen[n]={label:per_switch(label,pack[n],(view,arm[view[:,0]]!=arm[view[:,1]]),delta,stage2)
                   for label,view,stage2 in (("stage1_adjacent",first,False),("stage2_adjacent",second,True))}
    means={n:{stage:dict(zip(FIELDS,a[:,i,:].mean(0).tolist(),strict=True)) for i,stage in enumerate(STAGES)}
           for n,a in stages.items()}
    unchanged(ROOT/"accepted.json",{"checks_native_score_max_abs":checks,"factual_native_per_request":evidence,
              "fixed_official_weights":{"path":str(PRIOR_SCORER),"sha256":digest(PRIOR_SCORER)},
              "native_weights_are_original_policy_specific":True,
              "no_EC_only_removes_comfort_term_same_original_request_weights":True,"true_dispatch_choice_receipt":bind(ROOT/"choices.json"),
              "stage_averages":means,"comparison_paired_34_recordings":compare,"factual_adjacent_source_switch_diagnosis":chosen,
              "scenes":5912,"groups":225,"only_descriptive_given_actual_executions":True})
    print({n:{k:{"score":s["score"],"no_EC":s["score_excluding_EC"]} for k,s in m.items()} for n,m in means.items()},flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=("choices","report"))
    {"choices":choices,"report":report}[p.parse_args().phase]()

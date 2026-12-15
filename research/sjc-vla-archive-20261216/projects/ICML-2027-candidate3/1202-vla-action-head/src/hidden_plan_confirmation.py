"""Accept and score the original one-encoding students on the full independent confirmation."""

import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np

from agentinput_credit import INPUT
from credit_inertia import identity, publish, read
from credit_inertia_agentinput_export import load_arrays
from credit_inertia_formal_data import CONFIRM
from credit_inertia_select import no_ec
from hidden_plan_assess import OUT as SOURCE_HEAD
from residual_panel import ROOT
from controller_results import bootstrap


OUT=ROOT/"runs/hidden-plan-confirmation-v1"
CORE=OUT/"current"
EXTRA=OUT/"supplement"
NATIVE=ROOT/"evidence/native/hidden-plan-confirmation-v1"
LOCK=SOURCE_HEAD/"selection.json"
SCOPE="TUNE-confirmation"
MODES=("self_row","soft_row","teacher_row")
SEEDS=(1202,1203,1204)
N=15859
NOTE=ROOT/"notes/hidden-plan-confirmation-contract.md"


def main_names():
    return ["student-base"]+[f"student-{mode}-{leaf}" for mode in MODES
                              for leaf in [*(f"s{seed}" for seed in SEEDS),"ensemble"]]


def sanity():
    source=INPUT/SCOPE/"current"
    stage=read(CORE/"PASS.json")
    b=read(source/"PASS.json")
    if (stage["status"],stage["split"],stage["rows"],b["status"],b["observations"],b["contains_outcomes"])!=(
            "PASS",SCOPE,N,"PASS",N,False) or b["menu_sha256"]!=identity(source/"menu.npz"):
        raise ValueError("Confirmation current-only input or deployment coverage is not accepted")
    lock=read(LOCK)
    if lock["status"]!="PASS":
        raise ValueError("No frozen TRAIN validation strengths")
    # The independent 99-row DSW rank was accepted bitwise by the frozen DLC deployment.
    fixture=ROOT/"evidence/hidden-plan-deploy-dsw/rank-00.npz"
    live=ROOT/"runs/hidden-plan-dev-v1/rank-00.npz"
    ref=read(fixture.with_suffix(".json"))
    if ref["status"]!="PASS" or ref["rows"]!=99 or ref["weights"]!=identity(LOCK) or identity(fixture)!=ref["sha256"]:
        raise ValueError("Missing same-code current-only DSW witness")
    x,y=load_arrays(fixture),load_arrays(live)
    if set(x)!=set(y) or len(x["token"])!=99:
        raise ValueError("DSW witness and real development proof differ")
    for k in x:
        np.testing.assert_array_equal(x[k][:4],y[k][:4])
    tokens=read(CONFIRM)["tokens"]
    witnesses=[]
    manifest=read(CORE/"policies.json")
    members={r["name"]:r for r in manifest["policies"]}
    wanted=main_names()
    if not set(wanted)<=set(members) or len(tokens)!=N:
        raise ValueError("Missing required confirmation scoring arms")
    for rank in range(16):
        orig=source/f"rank-{rank:02d}"
        rowproof=read(orig/"PASS.json")
        forecast=CORE/f"rank-{rank:02d}.npz"
        modelproof=read(forecast.with_suffix(".json"))
        if (rowproof["status"]!="PASS" or modelproof["native_observations"]!=identity(orig/"PASS.json")
                or modelproof["weights"]!=identity(LOCK) or modelproof["sha256"]!=identity(forecast)):
            raise ValueError(f"Unexpected official input or frozen model on rank {rank}")
        menu=load_arrays(orig/"menu.npz")
        issued=load_arrays(forecast)
        indexes=issued["index"][:8]
        np.testing.assert_array_equal(issued["token"][:8],menu["token"][:8])
        np.testing.assert_array_equal(issued["token"][:8],[tokens[i] for i in indexes])
        np.testing.assert_array_equal(issued["base"][:8],menu["chosen"][:8])
        for policy in wanted:
            choice=issued[policy.removeprefix("student-")][:8]
            if not (menu["ids"][:8]==choice[:,None]).any(axis=1).all():
                raise ValueError("A student escaped its original K64")
        witnesses.extend(indexes.tolist())
    if len(set(witnesses))!=128:
        raise ValueError("Exactly 128 distinct real four-frame engineering requests are required")
    policies=[members[k] for k in wanted]
    for method in policies:
        path=Path(method["path"])
        if method["sha256"]!=identity(path):
            raise ValueError("Frozen prediction identity changed")
        with np.load(path,allow_pickle=False) as z:
            if z["token"].tolist()!=tokens:
                raise ValueError("Wrong confirmed singleton population")
    publish(CORE/"CORE.json",{"policies":policies})
    publish(CORE/"ENGINEERING-PASS.json",{"status":"PASS","rows":N,"scored_policies":len(wanted),
                     "dsw_requests_checked":4,"full_dsw_original_witness":99,"dlc_requests_checked":128,
                     "sample_indices":witnesses,"panel_sha256":identity(CONFIRM),"selection_sha256":identity(LOCK),
                     "policy_sha256":identity(CORE/"CORE.json"),"notes_sha256":identity(NOTE),"scores_read":0})


def score(part):
    root=CORE if part=="core" else EXTRA
    phase=read(root/"ENGINEERING-PASS.json")
    spec=root/("CORE.json" if part=="core" else "POLICIES.json")
    if (phase["status"],phase["rows"],phase["policy_sha256"])!=("PASS",N,identity(spec)):
        raise ValueError("Current-only inference or engineering gate is incomplete")
    dst=NATIVE/part
    cmd=[sys.executable,"-B","-u",str(ROOT/"src/eval_run.py"),"--split","TUNE",
         "--panel",str(CONFIRM),"--predictions",str(spec),"--out",str(dst),
         "--workers","28","--shards","2","--versions","v1.1","v2.2"]
    subprocess.run(cmd,check=True)
    r=read(dst/"PASS.json")
    if r["status"]!="PASS" or r["versions"]!={v:{"tokens":N,"policies":phase["scored_policies"]} for v in ("v1.1","v2.2")}:
        raise ValueError("Official independent confirmation coverage differs")
    publish(dst/"COVERAGE.json",{"status":"PASS","rows":N,"versions":r["versions"],
                     "prediction_sha256":identity(spec),"native_sha256":identity(dst/"PASS.json")})


def table(part):
    sys.path.insert(0,str(ROOT/"src/native"))
    import paired_native as pn

    root=CORE if part=="core" else EXTRA
    spec=root/("CORE.json" if part=="core" else "POLICIES.json")
    proof=read(NATIVE/part/"COVERAGE.json")
    keys=[r["name"] for r in read(spec)["policies"]]
    panels={}
    parsed={}
    for v in ("v1.1","v2.2"):
        split,tokens,_cases,_groups,sessions,roster=pn.cohort("tune-confirmation",v)
        fields=pn.score.V1_FIELDS if v=="v1.1" else pn.score.V2_FIELDS
        refs=pn.native_rows(NATIVE/part/v,keys,split,v,tokens)
        parsed[v]={r["name"]:pn.load_scores(r,tokens,tokens,fields,False).loc[tokens] for r in refs}
        panels[v]=roster
    if len(tokens)!=N or proof["prediction_sha256"]!=identity(spec) or proof["native_sha256"]!=identity(NATIVE/part/"PASS.json"):
        raise ValueError("Core report differs from admitted singleton inputs")
    units=np.array([sessions[t] for t in tokens])
    arrays={}
    for key in keys:
        a,b=parsed["v1.1"][key],parsed["v2.2"][key]
        arrays[key]=np.stack((a["score"].to_numpy(),b["score"].to_numpy(),no_ec(b)),axis=1)*100
        if not np.isfinite(arrays[key]).all():
            raise ValueError("A reported original official score is nonfinite")
    return arrays,units,panels


def summarize(part):
    arrays,units,panels=table(part)
    fields=("pdms","epdms","no_ec")
    metric=lambda a:dict(zip(fields,a.mean(0).tolist(),strict=True))

    def paired(left,right):
        return {k:bootstrap(units,(left-right)[:,i]) for i,k in enumerate(fields)}

    result={"status":"PASS","scope":SCOPE,"rows":N,"recordings":len(set(units)),
            "frozen_selection_sha256":identity(LOCK),"native_panels":panels,
            "actual_policy_means_points":{name:metric(a) for name,a in arrays.items()}}
    means={}
    comparisons={}
    if part=="core":
        base=arrays["student-base"]
        for mode in MODES:
            singles=[arrays[f"student-{mode}-s{s}"] for s in SEEDS]
            means[mode]={"two_seed_mean_points":metric(np.mean(singles[:2],axis=0)),
                         "three_seed_mean_points":metric(np.mean(singles,axis=0)),
                         "positive_v2_vs_base_seeds":sum(float((a-base)[:,1].mean())>0 for a in singles)}
        for control in ("base","soft_row","teacher_row"):
            a=[arrays[f"student-self_row-s{s}"] for s in SEEDS]
            b=[base if control=="base" else arrays[f"student-{control}-s{s}"] for s in SEEDS]
            real=arrays["student-self_row-ensemble"]
            ref=base if control=="base" else arrays[f"student-{control}-ensemble"]
            comparisons[control]={"same_seed":{s:paired(l,r) for s,l,r in zip(SEEDS,a,b,strict=True)},
                "two_seed_mean":paired(np.mean(a[:2],axis=0),np.mean(b[:2],axis=0)),
                "three_seed_mean":paired(np.mean(a,axis=0),np.mean(b,axis=0)),
                "actual_three_member_fusion":paired(real,ref)}
    else:
        core,u,_=table("core")
        np.testing.assert_array_equal(units,u)
        base=core["student-base"]
        key="student-self_row-ensemble"
        names=[f"student-self_row-s{s}" for s in SEEDS]
        for control in ("teacher-direct","val-strong-ensemble"):
            if control=="teacher-direct":
                a=[core[n] for n in names]
                b=[arrays[f"student-teacher-direct-s{s}"] for s in SEEDS]
                comparisons[control]={"same_seed":{s:paired(l,r) for s,l,r in zip(SEEDS,a,b,strict=True)},
                     "two_seed_mean":paired(np.mean(a[:2],axis=0),np.mean(b[:2],axis=0)),
                     "three_seed_mean":paired(np.mean(a,axis=0),np.mean(b,axis=0)),
                     "actual_three_member_fusion":paired(core[key],arrays["student-teacher-direct-ensemble"])}
            else:
                comparisons[control]={"actual_three_member_fusion":paired(core[key],arrays["student-val-strong-ensemble"])}
        for mode in MODES:
            comparisons[mode+"-actual-two-member-fusions"]={name:paired(value,base)
                           for name,value in arrays.items() if name.startswith(f"student-{mode}-pair-")}
    result["head_means"]=means
    result["paired_contrasts_points"]=comparisons
    publish(ROOT/"results"/("hidden-plan-confirmation-v1.json" if part=="core" else "hidden-plan-confirmation-supplement-v1.json"),result)
    print(part,"independent confirmation accepted",N,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("sanity","score","report","core-native"))
    p.add_argument("--part",choices=("core","supplement"),default="core")
    a=p.parse_args()
    if a.action=="sanity":
        sanity()
    elif a.action=="score":
        score(a.part)
    elif a.action=="core-native":
        sanity()
        score("core")
    else:
        summarize(a.part)

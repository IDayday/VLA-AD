"""Read complete native results from prospective studies on common forecasts and recover recording intervals."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

T=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(T/"src/edge_proposals"))
from point_external_pairs import BINDING,HARD_MAPPING,METRICS,load_cohort,load_mapping,official_rows,scene_scores
from source import sha
from train import json_file

OUT=T/"results/evening-scorecard"
STUDIES=("credible-ties","evening","feasible-imitation","physical-proposals","dense-opportunity","physical-rescore","expert-distill","source-recovery","local-consensus","reactive-choice")
def read(p):return json.loads(p.read_bytes())


def readout_confirmations():
    local=T/"runtime/edge-local-consensus"
    studies={"TUNE":local/"tune-confirmation/official/TUNE",
             "alternate_generators_C":local/"seed-robustness/confirm",
             "alternate_generators_NAVTEST":local/"seed-robustness/TEST"}
    accepted={}
    for study,home in studies.items():
        proof=home/"paired.json"
        if not proof.is_file():continue
        receipt=read(proof)
        forecasts=receipt.get("common_forecasts",receipt.get("forecasts"))
        if (forecasts!=sha(home/"exports.json") or set(receipt["results"])!={"v1","v2"}
                or any(result["native"]!=sha(home/("native-"+protocol)/"complete.json") for protocol,result in receipt["results"].items())):
            raise ValueError(f"Changed complete readout confirmation {study}")
        accepted[study]=dict(path=str(proof.relative_to(T)),sha256=sha(proof),**receipt)
    return accepted

def configs(v):
    split="NAVHARD" if v=="navhard" else "TEST"
    old=T/"runtime/edge-full-support/evaluation"/split
    for name,arm in (("reviewed","native-soft-mix-271011"),("original","original-271011"),("teacher-mixed","teacher-native-soft-mix-271011")):
        yield name,old/("official-"+v),arm,None,"Reviewed model/control"
    large=T/"runtime/edge-scale-support/evaluation"
    for name,part,arm in (("six-component","aux","six-components-l0"),("full-teacher-mixed","teacher","nativeT-softT-l0")):
        yield name,large/part/split/("native-"+v),arm,None,"Previously frozen full-source scorer"
    for treatment in (*STUDIES, "local-control-audit"):
        root=T/("runtime/edge-"+treatment) if treatment!="local-control-audit" else T/"runtime/edge-local-consensus/control-audit"
        path=root/"frozen-policy.json";home=root/"official"/split
        lock=home/"exports.json";verified=home/(v+"-verified.json")
        if not all(p.is_file() for p in (path,lock,verified)):continue
        decision=read(path);submission=read(lock);check=read(verified)
        if submission["bound"]!=sha(path) or check["export_sha256"]!=sha(lock) or check["native_sha256"]!=sha(home/("native-"+v)/"complete.json"):
            raise ValueError("The source nomination or its native submission changed")
        for arm,target in submission["aliases"].items():
            if treatment=="local-control-audit":
                role="Fixed mechanism control registered after the v2 result"
            elif treatment=="reactive-choice":
                role="Source B selected reactive/logged head" if arm in ("learned-idm","learned-logged") else "Frozen control"
            else:
                role="Overall B selection" if arm==decision["single_nomination"] else "Transfer selection" if arm==decision["transfer_nomination"] else "Frozen family/control"
            yield treatment+"/"+arm,home/("native-"+v),target,sha(path),role

def main():
    native={};results={};population=load_cohort(BINDING.read_bytes(),"NAVHARD")
    maps=load_mapping(HARD_MAPPING.read_bytes(),population,population)
    ref=T/"runtime/edge-full-support/evaluation/TEST/official-v2"
    f="native-soft-mix-271011"
    nav_frame=scene_scores(ref,read(ref/"complete.json"),f)
    near=T/"runtime/edge-full-support/evaluation/NAVHARD/official-navhard"
    hard_frame=pd.read_csv(near/f/"per-scene.csv.gz",usecols=["token","log_name"],dtype={"token":str}).set_index("token")
    for proto in ("v1","v2","navhard"):
        hard=proto=="navhard"
        rec=([hard_frame.loc[x,"log_name"].rsplit("_",2)[0] for x,y in maps] if hard else nav_frame.log_name.str.rsplit("_",n=2).str[0].to_numpy())
        groups,ix,cnt=np.unique(rec,return_inverse=True,return_counts=True)
        if len(groups)!=(34 if hard else 44):raise ValueError("Different base recording population")
        draws=np.random.default_rng(271106).multinomial(len(groups),np.full(len(groups),1/len(groups)),size=10000)
        denom=(draws@cnt)[:,None]
        raw={};info={}
        for k,p,alias,selection,status in configs(proto):
            receipt=p/"complete.json"
            if not receipt.is_file():continue
            proof=read(receipt);expected=5912 if hard else 12146
            if not proof["full_split_covered"] or proof["scenes"]!=expected or proof["protocol"]!=proto or (hard and (proof["groups"]!=225 or proof["hard_mapping_sha256"]!=sha(HARD_MAPPING))):
                raise ValueError("Incomplete native input")
            model=proof["models"][alias];sub=proof["predictions"][alias]
            file=Path(sub["file"])
            if sha(file)!=sub["sha256"]:raise ValueError("Forecast file changed")
            key=(str(p),alias)
            if key not in native:
                if hard:y=official_rows(p,proof,alias,set(population),maps)
                else:
                    df=scene_scores(p,proof,alias)
                    if not df.index.equals(nav_frame.index):raise ValueError("A different NAVTEST roster was used")
                    y=df[["score"]].to_numpy()
                native[key]=y*100
            raw[k]=native[key]
            info[k]=dict(value=model["value"],components=model.get("metric_values",{}),counts=model.get("metric_counts",{}),
                         submission=sub["sha256"],receipt=sha(receipt),native=str(p.relative_to(T)),arm=alias,freeze=selection,role=status)
            if abs(raw[k][:,0].mean()-info[k]["value"])>1.e-7:raise ValueError("Native mean mismatch")
        references=["reviewed","original","teacher-mixed","six-component","credible-ties/drivor-mean","credible-ties/central-e25",
                    "evening/absolute-m00","feasible-imitation/continue-drivor-mean","physical-rescore/old-native-mix-mean",
                    "physical-proposals/analytic-forward","dense-opportunity/six-components","dense-opportunity/permuted-r75-m00",
                    "reactive-choice/learned-logged","reactive-choice/learned-logged-at-idm-gate","reactive-choice/six-components",
                    "local-consensus/hard-behavior","local-consensus/drivor-mean","local-control-audit/same-epsilon-hard",
                    "local-control-audit/same-gate-winner-pull","local-control-audit/same-epsilon-ungated"]
        for root in STUDIES:
            path=T/("runtime/edge-"+root)/"frozen-policy.json"
            if not path.is_file():continue
            f=read(path)
            for key in ("absolute","ordinary","paired","permuted","fixed","matched"):
                if key in f.get("nominees",{}):references.append(root+"/"+f["nominees"][key])
        pairs={}
        metric=METRICS if hard else ("score",)
        for a in raw:
            for b in dict.fromkeys(references):
                if a==b or b not in raw:continue
                delta=raw[a]-raw[b]
                sums=np.stack([np.bincount(ix,weights=x) for x in delta.T],axis=1)
                ci=np.quantile((draws@sums)/denom,[.025,.975],axis=0).T
                pairs[a+" minus "+b]={m:dict(diff=float(y),ci95=z.tolist()) for m,y,z in zip(metric,delta.mean(0),ci,strict=True)}
        results[proto]=dict(recordings=len(groups),rows=len(population) if hard else len(nav_frame),pairing_units=len(ix),models=info,paired=pairs)
    v1=results["v1"]["models"];v2=results["v2"]["models"]
    for name in v1.keys()&v2.keys():
        if v1[name]["submission"]!=v2[name]["submission"]:raise ValueError("The two NAVTEST protocols did not receive the same submission for "+name)
    OUT.mkdir(parents=True,exist_ok=True);json_file(OUT/"navsim.json",dict(protocols=results,readout_confirmations=readout_confirmations(),bootstrap=10000,seed=271106,targets=dict(v1=94,v2=92,navhard=45)))
    print({v:len(c["models"]) for v,c in results.items()},flush=True)
if __name__=="__main__":main()

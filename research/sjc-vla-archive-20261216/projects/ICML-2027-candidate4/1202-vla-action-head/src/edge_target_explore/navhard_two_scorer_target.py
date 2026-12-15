"""Bind and compare all fixed score-layer arms on full v1 and NavHard."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import numpy as np
import pandas as pd
import torch

from anchor_explore import OLD,TASK,digest,read,unchanged,validated_score
from bc_expand import bind
import navhard_a_search as current
from navhard_selector_fit import intervals
from navhard_two_scorer_actor import NAMES,RULES,ScorerFactorial
from navhard_two_scorer_study import LOCK,ROOT
from recording_selection import per_scene

TARGET=ROOT/"target"
SPLITS={"TEST":"v1","NAVHARD":"navhard"}


def ready():
    source=read(ROOT/"source-accepted.json")
    if not source["advance_complete_registered_target_factorial"] or source["frozen"]!=bind(LOCK):
        raise ValueError("The frozen genuine source check did not justify target scoring")
    unchanged(TARGET/"authority.json",{"positive_physical_source_authority":bind(ROOT/"source-accepted.json"),"family":bind(LOCK),
                                      "no_target_threshold_or_reference_changed":True,"semantic_full_policies":8})
    return read(LOCK)


@torch.inference_mode()
def predict(args):
    split,indices=args
    torch.set_num_threads(1)
    m,_,aux=current.inputs(split)
    actor=ScorerFactorial(read(LOCK))
    plan=np.empty((len(indices),len(NAMES),8,3),np.float32)
    for start in range(0,len(indices),24):
        rows=indices[start:start+24]
        x=m.gather(rows)
        h=torch.from_numpy(np.array(aux[rows],copy=True))
        for j in range(len(rows)):
            p,_=actor(x["z"][j:j+1],x["query"][j:j+1],h[j:j+1])
            plan[start+j]=np.stack([p[k][0] for k in NAMES])
    return indices,plan


def export(split):
    authority=ready()
    m,keys,_=current.inputs(split)
    groups=np.argsort(m.coordinates[:,0],kind="stable")
    data=np.empty((len(keys),len(NAMES),8,3),np.float32)
    with ProcessPoolExecutor(max_workers=10,mp_context=multiprocessing.get_context("spawn")) as pool:
        for slots,p in pool.map(predict,[(split,rows) for rows in np.array_split(groups,10)]):
            data[slots]=p
    f=TARGET/split
    f.mkdir(parents=True,exist_ok=True)
    definitions={}
    index={name:n for n,name in enumerate(NAMES)}
    for family in RULES:
        default=family+"-00"
        prior=authority["native_default_receipts"][family][SPLITS[split]]
        known=prior["forecast"]
        path=TASK/known["path"]
        expected=read(path)
        before=np.asarray([expected[t] for t in keys],np.float32)
        if (not np.array_equal(before.view(np.uint32),data[:,index[default]].view(np.uint32))
                or known!=bind(path) or len(before)!=len(keys)):
            raise ValueError("The calibrated/default physical forecasts changed in the scorer factorial")
        native=prior.get("native",{"path":prior.get("native_receipt"),"sha256":prior.get("native_receipt_sha256")})
        definitions[default]={"forecast":known,"original_native":native,"old_arm":prior["official_name"],"reused_bitwise":True}
    alias={}
    for name,p in zip(NAMES,data.transpose(1,0,2,3),strict=True):
        if not np.isfinite(p).all():
            raise ValueError("Missing predictions in the numerical full study")
        duplicate=next((k for k in definitions if np.array_equal(p.view(np.uint32),data[:,index[k]].view(np.uint32))),None)
        if duplicate is None:
            file=f/(name+".json")
            unchanged(file,dict(zip(keys.tolist(),p.tolist(),strict=True)))
            definitions[name]={"forecast":bind(file),"reused_bitwise":False}
        alias[name]=duplicate or name
    unchanged(f/"command-receipts.json",{"frozen":bind(LOCK),"actual_observations":len(keys),"filed":definitions,"aliases":alias,
             "two_native_default_controls_reproduced_each_observation":2*len(keys),"real_current_causal_feature_plan":m.plan_sha})


def score(split,law):
    f=TARGET/split
    pre=read(f/"command-receipts.json")
    new={k:v for k,v in pre["filed"].items() if not v["reused_bitwise"] and k.startswith(law+"-")}
    proto=SPLITS[split]
    final=f/(proto+"-"+law)
    if not new:
        unchanged(f/(proto+"-"+law+"-aliases.json"),{"all_forecasts_reuse_a_native_equivalent":True})
        return
    if final.exists():
        return
    with TemporaryDirectory(dir=f) as directory:
        out=Path(directory)/"trial"
        args=[sys.executable,"-Bu","src/score_policies.py","--protocol",proto,"--split",split,"--workers","16",
              "--verify-scenes","16","--output",str(out)]
        for name,x in new.items():
            p=TASK/x["forecast"]["path"]
            if bind(p)!=x["forecast"]:
                raise ValueError("Changed evaluated exact physical policy")
            args+=["--predictions",f"{name}={p}"]
        subprocess.run(args,cwd=TASK,check=True)
        out.rename(final)


def report():
    from official import BINDING,HARD_MAPPING,METRICS,load_cohort,load_mapping,official_rows
    cases=load_cohort(BINDING.read_bytes(),"NAVHARD")
    mapping=load_mapping(HARD_MAPPING.read_bytes(),cases,cases)
    canonical,values={},{}
    baseline_log=None
    official_log=TASK/"runtime/edge-external/proposal-ensemble-exact-cpu/official/TEST/native-v2/complete.json"
    logs=per_scene(official_log.parent,read(official_log),"proposal-ensemble-se2-mean").log_name
    navsim_log=logs.str.rsplit("_",n=2).str[0].to_numpy()
    for split,proto in SPLITS.items():
        root=TARGET/split
        spec=read(root/"command-receipts.json")
        values[proto]={}
        for name,label in spec["aliases"].items():
            entry=spec["filed"][label]
            original=entry["reused_bitwise"]
            path=TASK/entry["original_native"]["path"] if original else root/(proto+"-"+label.split("-")[0])/"complete.json"
            arm=entry["old_arm"] if original else label
            if original and bind(path)!=entry["original_native"]:
                raise ValueError("Native default physical artifacts changed")
            file=read(path)
            if file["predictions"][arm]["sha256"]!=entry["forecast"]["sha256"] or not file["full_split_covered"]:
                raise ValueError("Full native score does not match physical forecast")
            if split=="TEST":
                st=per_scene(path.parent,file,arm)
                if not st.index.equals(logs.index):
                    raise ValueError("NAVTEST common assessment partition changed")
                values[proto][name]=100*st.score.to_numpy()
                scores=validated_score(path,arm,entry["forecast"]["sha256"],"v1")
            else:
                if (file["scenes"],file["groups"],file["hard_mapping_sha256"],file["binding_sha256"])!=(5912,225,digest(HARD_MAPPING),digest(BINDING)):
                    raise ValueError("Changed NavHard reactive schedule")
                values[proto][name]=100*official_rows(path.parent,file,arm,set(cases),mapping)
                scores={k:file["models"][arm][k] for k in METRICS}
                src=pd.read_csv(path.parent/arm/"per-scene.csv.gz",dtype={"token":str},usecols=["token","log_name"]).set_index("token").log_name
                row=np.asarray([src[a].rsplit("_",2)[0] for a,_ in mapping])
                if baseline_log is not None and not np.array_equal(row,baseline_log):
                    raise ValueError("Physical recording pairing changed")
                baseline_log=row
            canonical.setdefault(name,{})[proto]={"native":bind(path),"predictions":entry["forecast"],"native_arm":arm,
                                                    "scores":scores,"default_reused":original,"alias":label}
    report={}
    for law in RULES:
        a,b,c,d=[law+"-"+k for k in ("00","10","01","11")]
        report[law]={}
        for p,labels in (("v1",navsim_log),("navhard",baseline_log)):
            data=values[p]
            differences={"soft271011_only":data[b]-data[a],"soft271012_only":data[c]-data[a],
                         "both":data[d]-data[a],"interaction":data[d]-data[b]-data[c]+data[a]}
            report[law][p]={key:(intervals(v,labels) if v.ndim==1 else {
                            part:intervals(v[:,i],labels) for i,part in enumerate(METRICS)
                         }) for key,v in differences.items()}
    qualifies=[n for n,r in canonical.items() if r["v1"]["scores"]["value"]>=94 and r["navhard"]["scores"]["value"]>=45]
    unchanged(TARGET/"accepted.json",{"registry":bind(TARGET/"authority.json"),"full_roles":canonical,"paired_factorial":report,
              "native":12146,"official_navhard_requests":5912,"official_navhard_groups":225,"target_selects_only_if_full_thresholds":qualifies,
              "effect_is_existing_score_layer_substitution_not_isolated_label_site":True})
    print({n:(v["v1"]["scores"]["value"],v["navhard"]["scores"]["value"]) for n,v in canonical.items()},flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=("ready","export","score","report"))
    p.add_argument("--split",choices=SPLITS)
    p.add_argument("--law",choices=RULES)
    a=p.parse_args()
    if a.phase in ("ready","report"):
        (ready if a.phase=="ready" else report)()
    elif a.phase=="export":
        export(a.split)
    else:
        score(a.split,a.law)

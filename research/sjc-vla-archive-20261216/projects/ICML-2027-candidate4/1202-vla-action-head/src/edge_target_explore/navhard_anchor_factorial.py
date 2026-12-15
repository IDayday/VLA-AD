"""Apply the registered reference-only factorial on full native v1 and NavHard."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
import torch

from anchor_explore import OLD,TASK,read,unchanged,validated_score
from bc_expand import bind
import navhard_a_search as current
from navhard_anchor_factorial_actor import Factorial,RULES,load_policy

ROOT=OLD/"navhard-six-anchor-factorial"
PLAN=TASK/"research/edge-navhard-six-anchor-factorial.md"
ACTOR=Path(__file__).with_name("navhard_anchor_factorial_actor.py")
LOCK=ROOT/"frozen.json"
REUSE={"e40-d100":"joint-e40-a00","e80-d000":"six-hard-mean"}
SPLITS={"TEST":"v1","NAVHARD":"navhard"}


def source_truth():
    six=OLD/"navhard-six-drivor"
    hard=OLD/"six-hard-closure/NAVTEST"
    integrity=read(OLD/"navhard-b-control-decomposition/accepted.json")["immutable_B_and_controls"]["six-hard-mean"]
    nav=six/"accepted.json"
    noec=read(nav)["candidates"]["joint-e40-a00"]
    def reused(old_key,protocol,where,forecast):
        native=read(TASK/where["path"])
        arm=REUSE[old_key]
        if where!=bind(TASK/where["path"]) or forecast!=bind(TASK/forecast["path"]) or native["predictions"][arm]["sha256"]!=forecast["sha256"]:
            raise ValueError("One of the prior factor endpoints does not bind the exact physical trajectory")
        return {"native":where,"forecast":forecast,"protocol":protocol,"original_name":arm}
    return {
        "TEST":{
            "e40-d100":reused("e40-d100","v1",bind(six/"TEST/v1/complete.json"),bind(six/"TEST/joint-e40-a00.json")),
            "e80-d000":reused("e80-d000","v1",bind(hard/"v1/complete.json"),read(hard/"forecast.json")["physical_prediction"]),
        },"NAVHARD":{
            "e40-d100":reused("e40-d100","navhard",noec["navhard"]["native"],noec["navhard"]["prediction"]),
            "e80-d000":reused("e80-d000","navhard",integrity["native"],bind(OLD/"navhard-b-control-decomposition/six-hard-mean.json")),
        },
    }


def prepare():
    previous=OLD/"navhard-six-drivor/frozen.json"
    bank=read(previous)["assets"]
    frozen={"plan":bind(PLAN),"actor":bind(ACTOR),"same_six_sources":bank,"menu":RULES,
            "source_families":bind(previous),"initial_existing_endpoints":source_truth(),
            "number_of_semantic_test_selections":10,"two_complete_original_protocols":SPLITS,"one_fallback_B":True}
    unchanged(LOCK,frozen)
    for name,r in RULES.items():
        unchanged(ROOT/"policies"/(name+".json"),{"mode":name,"rule":r,"same_six_sources":bank,
                  "fully_frozen_family":bind(LOCK),"actor":bind(ACTOR)})
    return frozen


def smoke():
    prepare()
    torch.set_num_threads(1)
    with np.load(TASK/"delivery/edge-g2-94-92/example-features.npz",allow_pickle=False) as f:
        z,q,h=[torch.from_numpy(f[k]) for k in ("z","query","aux")]
        tokens=f["tokens"].tolist()
    bank=Factorial(read(LOCK)["same_six_sources"])
    old=read(LOCK)["initial_existing_endpoints"]["TEST"]
    refs={k:read(TASK/r["forecast"]["path"]) for k,r in old.items()}
    ranks={k:load_policy(ROOT/"policies"/(k+".json")) for k in RULES}
    with torch.inference_mode():
        for i,t in enumerate(tokens):
            inp=(z[i:i+1],q[i:i+1],h[i:i+1])
            many=bank(*inp)
            for k,value in many.items():
                if not np.array_equal(value.view(np.uint32),ranks[k](*inp).numpy().view(np.uint32)):
                    raise ValueError("Joint family instrumenter altered an exact causal deployed policy")
                if k in refs and not np.array_equal(value[0].view(np.uint32),np.asarray(refs[k][t],np.float32).view(np.uint32)):
                    raise ValueError("Existing native factor endpoint not bitwise reproduced on actual observations")
    unchanged(ROOT/"engineering.json",{"frozen":bind(LOCK),"n_causal":len(tokens),"all_ten_separate_actor_parity":len(tokens)*10,
              "both_prior_endpoint_pose_parity":len(tokens)*2})


@torch.inference_mode()
def part(work):
    side,rows=work
    torch.set_num_threads(1)
    m,_,aux=current.inputs(side)
    bank=Factorial(read(LOCK)["same_six_sources"])
    outputs={n:np.empty((len(rows),8,3),np.float32) for n in RULES}
    for start in range(0,len(rows),32):
        take=rows[start:start+32]
        observed=m.gather(take)
        h=torch.from_numpy(np.array(aux[take],copy=True))
        for i in range(len(take)):
            exact=bank(observed["z"][i:i+1],observed["query"][i:i+1],h[i:i+1])
            for name,result in exact.items():
                outputs[name][start+i]=result[0]
    return rows,outputs


def export(split):
    frozen=prepare()
    m,tokens,_=current.inputs(split)
    folder=ROOT/split
    folder.mkdir(parents=True,exist_ok=True)
    order=np.argsort(m.coordinates[:,0],kind="stable")
    parts=[(split,k) for k in np.array_split(order,10) if len(k)]
    out={n:np.full((len(tokens),8,3),np.nan,np.float32) for n in RULES}
    with ProcessPoolExecutor(max_workers=len(parts),mp_context=multiprocessing.get_context("spawn")) as pool:
        for ids,data in pool.map(part,parts):
            for name,v in data.items():
                out[name][ids]=v
    existing=frozen["initial_existing_endpoints"][split]
    evidence={}; aliases={}; new={}
    for name,proof in existing.items():
        fp=proof["forecast"]
        path=TASK/fp["path"]
        cached=read(path)
        expected=np.asarray([cached[t] for t in tokens],np.float32)
        if (not np.array_equal(out[name].view(np.uint32),expected.view(np.uint32)) or len(cached)!=len(tokens)):
            raise ValueError("Earlier endpoint no longer matches this exact current full cohort")
        evidence[name]=fp
        aliases[name]=name
    for name,p in out.items():
        if not np.isfinite(p).all():
            raise ValueError("Incomplete real full-cohort factor")
        if name in aliases:
            continue
        equivalent=next((n for n in evidence if np.array_equal(out[n].view(np.uint32),p.view(np.uint32))),None)
        if equivalent is None:
            where=folder/(name+".json")
            unchanged(where,dict(zip(tokens.tolist(),p.tolist(),strict=True)))
            evidence[name]=bind(where)
            new[name]=evidence[name]
        aliases[name]=equivalent or name
    unchanged(folder/"exports.json",{"signed_family":bind(LOCK),"coverage":len(tokens),
                          "same_causal_feature_source":m.plan_sha,"semantic_arms":10,"unique":evidence,
                          "aliases":aliases,"new_forecasts":new,"reused_endpoints_bitwise_per_cohort":len(tokens)*len(existing)})


def score(split,row):
    root=ROOT/split
    forecasts=read(root/"exports.json")
    order=SPLITS[split]
    names={k:v for k,v in forecasts["new_forecasts"].items() if k.startswith(row+"-")}
    if not names:
        unchanged(root/(order+"-"+row+"-duplicate.json"),{"exports":bind(root/"exports.json"),"new_native_arms":0})
        return
    out=root/(order+"-"+row)
    if out.exists():
        return
    with TemporaryDirectory(dir=root) as d:
        stage=Path(d)/"native"
        argv=[sys.executable,"-Bu","src/score_policies.py","--split",split,"--protocol",order,"--workers","16",
              "--verify-scenes","16","--output",str(stage)]
        for name,p in names.items():
            path=TASK/p["path"]
            if bind(path)!=p:
                raise ValueError("Changed exact cohort output before native aggregation")
            argv+=["--predictions",f"{name}={path}"]
        subprocess.run(argv,cwd=TASK,check=True)
        stage.rename(out)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase",choices=("prepare","smoke","export","score"))
    cli.add_argument("--split",choices=SPLITS)
    cli.add_argument("--row",choices=("e40","e80"))
    a=cli.parse_args()
    if a.phase in ("prepare","smoke"):
        (prepare if a.phase=="prepare" else smoke)()
    elif a.phase=="export":
        export(a.split)
    else:
        score(a.split,a.row)

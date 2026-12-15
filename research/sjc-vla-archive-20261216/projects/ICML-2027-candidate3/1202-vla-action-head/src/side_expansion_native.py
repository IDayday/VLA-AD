"""Recompute exact singleton-style native labels only for newly admitted TRAIN rows."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
from time import monotonic

import numpy as np

import clean_bank_score as native
from clean_bank import score
from credit_inertia import publish, read
from credit_inertia_agentinput_export import load_arrays, pack
from residual_panel import sha
from side_expansion_data import NEW, OBS, ORIGINAL, OUT, PLAN, SIZE, WAVES, WIDTH, admit
from tracking_geometry import load_vocabulary


VERSIONS=("v1.1","v2.2")
LABELS=OUT/"labels"


def setup(version):
    score.initialize(version,"TRAIN",.1,LABELS/f"runtime-{version}")
    native.poses=load_vocabulary().astype(np.float64)


def compute(task):
    i,token,log,path,ids,version=task
    cache=score.load_cache(path)
    score.verify_cache_identity(cache,version,log,token)
    values=native.vectorized_labels(cache,ids,version)
    if (not np.isfinite(values).all() or (values<0).any() or (values>1).any()):
        raise ValueError(f"Invalid native batch at original TRAIN {token}")
    error=0.
    checked=i%8==0
    if checked:
        k=(i*43+9)%64
        single=native.native_labels(cache,int(ids[k]),version,"TRAIN",log,token)
        error=float(np.abs(single-values[k]).max())
        if error>1e-9:
            raise ValueError(f"Candidate-wise native singleton verification differs for {version} {token}: {error}")
    return i,values.astype(np.float32),checked,error


def wave(version,wave_no,workers):
    admit()
    started=monotonic()
    loc=LABELS/version/f"wave-{wave_no:02d}"
    loc.mkdir(parents=True,exist_ok=True)
    approved=read(NEW/"PASS.json")
    expected={"version":version,"wave":wave_no,"observation_sha256":sha(NEW/"PASS.json"),
              "plan_sha256":sha(PLAN),"source_menu_sha256":approved["menu_sha256"]}
    if approved["status"]!="PASS" or approved["menu_sha256"]!=sha(NEW/"menu.npz"):
        raise ValueError("Candidate readout precedes official label access")
    filename=loc/"labels.npz"
    marker=loc/"PASS.json"
    if marker.exists():
        proof=read(marker)
        if proof["identity"]!=expected or proof["sha256"]!=sha(filename):
            raise ValueError("Existing frozen native label wave changed")
        return
    menu=load_arrays(NEW/"menu.npz")
    plan=read(PLAN)
    if menu["token"].tolist()!=plan["missing"]:
        raise ValueError("Additional official fit tokens differed from population freeze")
    directory,_,_=score.population("TRAIN",version)
    a=wave_no*WIDTH
    b=min(a+WIDTH,SIZE)
    inds=np.arange(a,b)
    jobs=[]
    for i in inds:
        token=menu["token"][i]
        log,path=directory[token]
        if not path.is_file():
            raise FileNotFoundError(f"Missing original native TRAIN cache at {token}")
        jobs.append((i,token,log,path,menu["ids"][i],version))
    with ProcessPoolExecutor(max_workers=min(workers,len(jobs)),initializer=setup,initargs=(version,),
                             mp_context=multiprocessing.get_context("fork")) as pool:
        rows=list(pool.map(compute,jobs,chunksize=4))
    if [r[0] for r in rows]!=inds.tolist():
        raise ValueError("Incomplete native label wave")
    values=np.stack([r[1] for r in rows])
    fields=score.V1_FIELDS if version=="v1.1" else native.V2_FIELDS
    if values.shape!=(len(inds),64,len(fields)):
        raise ValueError("Incorrect native action labels shape")
    pack(filename,token=menu["token"][inds],ids=menu["ids"][inds],fields=np.array(fields),values=values)
    publish(marker,{"status":"PASS","identity":expected,"sha256":sha(filename),"rows":len(inds),
             "candidate_labels":int(len(inds))*64,"independent_singletons":sum(r[2] for r in rows),
             "max_singleton_error":max(r[3] for r in rows),"seconds":monotonic()-started})


def combine():
    admit()
    plan=read(PLAN)
    newmenu=load_arrays(NEW/"menu.npz")
    reference=ORIGINAL/"learning"
    previous=read(reference/"PASS.json")
    if previous["sha256"]!=sha(reference/"feedback.npz"):
        raise ValueError("Original native supervision changed")
    old=load_arrays(reference/"feedback.npz")
    if old["token"].tolist()!=load_arrays(ORIGINAL/"TRAIN/menu.npz")["token"].tolist():
        raise ValueError("Reused original features and labels do not agree")
    menu=load_arrays(OBS/"menu.npz")
    tables=[]
    refs={}
    for v in VERSIONS:
        values=[]
        refs[v]=[]
        for w in range(WAVES):
            folder=LABELS/v/f"wave-{w:02d}"
            r=read(folder/"PASS.json")
            path=folder/"labels.npz"
            arr=load_arrays(path)
            a=w*WIDTH
            b=min(a+WIDTH,SIZE)
            if (r["status"]!="PASS" or r["identity"]["plan_sha256"]!=sha(PLAN) or r["sha256"]!=sha(path)
                    or arr["token"].tolist()!=plan["missing"][a:b] or not np.array_equal(arr["ids"],newmenu["ids"][a:b])):
                raise ValueError("Changed native wave menu or output")
            values.append(arr["values"])
            refs[v].append(sha(folder/"PASS.json"))
        tables.append(np.concatenate(values))
    native_one,native_two=tables
    if list(native.V2_FIELDS[:8])!=old["fields_order"].tolist():
        raise ValueError("New and original V2 native factor order differ")
    extra=np.stack((native_one[:,:,score.V1_FIELDS.index("score")],native_two[:,:,native.V2_FIELDS.index("score_no_ec")]),axis=-1)
    tokens=np.r_[old["token"],newmenu["token"]]
    perm={t:i for i,t in enumerate(tokens)}
    order=np.array([perm[t] for t in plan["tokens"]])
    if not np.array_equal(menu["token"],tokens[order]) or not np.array_equal(
            menu["ids"],np.concatenate((old["ids"],newmenu["ids"]))[order]):
        raise ValueError("Extended labels differ from the original shared K64 candidate IDs")
    training=OUT/"learning"
    training.mkdir(parents=True,exist_ok=True)
    path=training/"feedback.npz"
    pack(path,token=menu["token"],ids=menu["ids"],unary=np.concatenate((old["unary"],extra))[order],
         fields=np.concatenate((old["fields"],native_two[:,:,:8]))[order])
    publish(training/"PASS.json",{"status":"PASS","sha256":sha(path),"observations":len(order),
             "fit":63089,"hold_and_validation":6144,"fresh_native_fit":SIZE,"new_native":refs,
             "original_native_sha256":previous["sha256"],"plan_sha256":sha(PLAN)})


class ExpandedTruth:
    """The frozen SideHead loss uses native unary values and factors only."""

    def __init__(self,source,obs,device,smoke=False):
        import torch

        proof=read(source/"PASS.json")
        if smoke or proof["status"]!="PASS" or proof["sha256"]!=sha(source/"feedback.npz"):
            raise ValueError("Incomplete true native training feedback")
        z=load_arrays(source/"feedback.npz")
        np.testing.assert_array_equal(obs.tokens,z["token"])
        np.testing.assert_array_equal(obs.ids.cpu().numpy(),z["ids"])
        self.fit=np.arange(proof["fit"])
        self.evaluation=np.arange(proof["fit"],len(obs.tokens))
        self.y=torch.as_tensor(z["unary"][self.fit],device=device)
        self.factors=torch.as_tensor(z["fields"][self.fit],device=device)
        self.proof=proof["sha256"]


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=("wave","combine"))
    p.add_argument("--version",choices=VERSIONS)
    p.add_argument("--wave",type=int)
    p.add_argument("--workers",type=int,default=48)
    a=p.parse_args()
    if a.phase=="combine":
        combine()
    elif a.version is None or a.wave is None or not 0<=a.wave<WAVES or not 1<=a.workers<=60:
        p.error("Select a registered native wave, version and worker budget")
    else:
        wave(a.version,a.wave,a.workers)

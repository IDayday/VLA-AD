"""Match the six-proposal inference budget and replace v1 reference choice with v1 argmax."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
import torch

from anchor_explore import TASK,read,unchanged,validated_score
from bc_expand import array,bind,mapper
from human_anchor_assets import load_ensemble
from human_same_anchor_study import LOCK,NUMERIC,ROOT
from human_same_anchor_transfer import TRANSFER
from navhard_selector_fit import intervals
from recording_selection import per_scene

HOME=ROOT/"v1-argmax-control"
NAME="six-v1-argmax-mean"


@torch.inference_mode()
def actual(rows):
    torch.set_num_threads(1)
    m=mapper("TEST")
    status=array("TEST","aux")
    net,backend=load_ensemble(bind(NUMERIC))
    plans=np.empty((len(rows),8,3),np.float32)
    for begin in range(0,len(rows),24):
        ids=rows[begin:begin+24]
        x=m.gather(ids)
        state=torch.from_numpy(np.array(status[ids],copy=True))
        for i in range(len(ids)):
            observed=net.original.model.observations(x["z"][i:i+1],x["query"][i:i+1],state[i:i+1])
            selected=[]
            for candidate in net.generators.values():
                pose,score=candidate(*observed)
                raw=score.sigmoid()[0,:,0]
                selected.append(pose[0,raw.argmax()].numpy())
            chosen=np.stack(selected)[None]
            rep,_=backend.medoid(chosen)
            plans[begin+i]=backend.se2_mean(chosen,rep)[0]
    return rows,plans


def prepare():
    a=read(TRANSFER/"frozen.json")
    if a["NAVTEST_v1"]["value"]<94 or a["shared_numeric_assets"]!=bind(NUMERIC):
        raise ValueError("The analysis requires the exact registered same human A")
    unchanged(HOME/"frozen.json",{"numeric_only":bind(NUMERIC),"A_identity":bind(TRANSFER/"frozen.json"),
                                 "A_forecast":a["forecast"],"A_native":a["NAVTEST_v1"],"copied_same_six_heads_and_score_channel":True,
                                 "comparison_rule":"highest v1 score per generator, original tie by slot order, SE(2) equal mean",
                                 "no_change_to_A_or_B":True})


def export():
    prepare()
    m=mapper("TEST")
    keys=array("TEST","token").astype(str)
    x=np.full((len(keys),8,3),np.nan,np.float32)
    jobs=np.array_split(np.argsort(m.coordinates[:,0],kind="stable"),10)
    with ProcessPoolExecutor(max_workers=len(jobs),mp_context=multiprocessing.get_context("spawn")) as pool:
        for rows,p in pool.map(actual,jobs):
            x[rows]=p
    if len(set(keys))!=12146 or not np.isfinite(x).all():
        raise ValueError("The no-reference control needs the same actual complete test population")
    authority=read(HOME/"frozen.json")
    a=read(TASK/authority["A_forecast"]["path"])
    delta=np.linalg.norm(x[...,:2]-np.asarray([a[t] for t in keys],np.float32)[...,:2],axis=-1).max(1)
    output=HOME/(NAME+".json")
    unchanged(output,dict(zip(keys.tolist(),x.tolist(),strict=True)))
    unchanged(HOME/"forecast.json",{"command_predictions":bind(output),"exact_a":authority["A_forecast"],
              "total_observed":len(keys),"gt_1cm":int((delta>.01).sum()),"gt_0_5m":int((delta>.5).sum()),
              "max_trajectory_difference_m":float(delta.max()),"same_physical_causal_feature_plan":m.plan_sha})
    print(len(keys),int((delta>.01).sum()),flush=True)


def native():
    forecast=read(HOME/"forecast.json")["command_predictions"]
    output=HOME/"v1"
    if output.exists():
        return
    with TemporaryDirectory(dir=HOME) as folder:
        stage=Path(folder)/"native"
        subprocess.run([sys.executable,"-Bu","src/score_policies.py","--protocol","v1","--split","TEST",
                        "--workers","16","--verify-scenes","16","--output",str(stage),
                        "--predictions",f"{NAME}={TASK/forecast['path']}"],cwd=TASK,check=True)
        stage.rename(output)


def report():
    a=read(TRANSFER/"frozen.json")
    proof=read(HOME/"forecast.json")
    own=HOME/"v1/complete.json"
    control=validated_score(own,NAME,proof["command_predictions"]["sha256"],"v1")
    left=TASK/a["NAVTEST_v1"]["native_receipt"]
    observed=per_scene(left.parent,read(left),a["name"])
    baseline=per_scene(own.parent,read(own),NAME)
    source=TASK/"runtime/edge-external/proposal-ensemble-exact-cpu/official/TEST/native-v2/complete.json"
    logs=per_scene(source.parent,read(source),"proposal-ensemble-se2-mean").log_name
    if not (logs.index.equals(observed.index) and logs.index.equals(baseline.index)):
        raise ValueError("Need the same physical episodes and official recording roster")
    partitions=logs.str.rsplit("_",n=2).str[0].to_numpy()
    if len(set(partitions))!=44:
        raise ValueError("Wrong recording cluster population")
    difference=intervals(100*(observed.score-baseline.score).to_numpy(),partitions)
    unchanged(HOME/"accepted.json",{"definition":bind(HOME/"frozen.json"),"A":a["NAVTEST_v1"],"score_only":control,
                                  "paired_A_minus_score_only":difference,"original_forecast_change":bind(HOME/"forecast.json"),
                                  "recordings":44,"observations":12146,"recording_source":bind(source)})
    print(a["NAVTEST_v1"]["value"],control["value"],difference,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("prepare","export","score","report"))
    {"prepare":prepare,"export":export,"score":native,"report":report}[parser.parse_args().phase]()

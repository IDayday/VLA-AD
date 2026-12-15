"""Avoid replaying byte-identical policies in a scene while preserving all official outputs."""

import lzma
import os
from pathlib import Path
import sys
from time import monotonic

for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[key]="1"

import numpy as np

from source_panel import ROOT, TASK, bind, once, read

sys.path.insert(0,str(TASK/"src"))
import score_policies as native
from score_navsim import BINDING, load_cohort
from score_pack import read as read_bytes

ORIGINAL=native.reactive


def replay(payload, plans):
    representatives={}
    expanded=[]
    for index,pose in enumerate(plans):
        expanded.append(representatives.setdefault(pose.tobytes(),(len(representatives),index))[0])
    if len(representatives)==len(plans):
        return ORIGINAL(payload,plans)
    idx=[i for _,i in representatives.values()]
    metrics,states,points,cache=ORIGINAL(payload,plans[idx])
    return metrics[expanded],states[expanded],points[expanded],cache


def smoke():
    output=ROOT/"exact-native-smoke"
    output.mkdir(parents=True,exist_ok=True)
    cohort=load_cohort(BINDING.read_bytes(),"TRAIN")
    source=ROOT/"A/source.npz"
    native.initialize(output,"navhard")
    rows=[]
    with np.load(source,allow_pickle=False) as z:
        selected=(0,1)
        for i in selected:
            key=z["tokens"][i]
            raw=lzma.decompress(read_bytes(Path(cohort[key]["cache_v2"])))
            commands=z["poses"][i,[0,1,2,3,4,5,0,4,5]]
            start=monotonic()
            old=ORIGINAL(raw,commands)
            reference_seconds=monotonic()-start
            start=monotonic()
            fresh=replay(raw,commands)
            dedup_seconds=monotonic()-start
            if (any(not np.array_equal(x,y) for x,y in zip(old[:3],fresh[:3],strict=True)) or
                    (old[3].log_name,old[3].timepoint.time_us,old[3].scene_type) !=
                    (fresh[3].log_name,fresh[3].timepoint.time_us,fresh[3].scene_type)):
                raise ValueError("Identical action reuse changed the true IDM evaluator input or output")
            rows.append({"token":str(key),"arms":len(commands),"unique":len({p.tobytes() for p in commands}),
                         "original_s":reference_seconds,"exact_reuse_s":dedup_seconds,
                         "metrics":True,"simulated_states":True,"endpoints":True})
    once(output/"complete.json",{"status":"NATIVE_IDENTICAL_ACTION_PARITY","case_scope":"TRAIN only",
                                 "code":bind(Path(__file__)),"source":bind(source),"rows":rows})
    for r in rows:print(r,flush=True)


if __name__=="__main__":
    if sys.argv[1:]==["smoke"]:
        smoke()
    else:
        parity=read(ROOT/"exact-native-smoke/complete.json")
        if parity["status"]!="NATIVE_IDENTICAL_ACTION_PARITY" or parity["code"]!=bind(Path(__file__)):
            raise ValueError("Require exactness probe for the scoring entry point")
        native.reactive=replay
        native.main()

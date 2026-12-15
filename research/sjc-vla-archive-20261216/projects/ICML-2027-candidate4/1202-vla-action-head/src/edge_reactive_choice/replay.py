"""Score actual TRAIN commands under the official IDM traffic policy with restartable parts."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from time import monotonic
import lzma
import multiprocessing
import os
from pathlib import Path
import sys

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np

from source_panel import ARMS, PILOT, ROOT, TASK, bind, once, read, sha

sys.path.insert(0, str(TASK / "src"))
import score_policies as engine
from score_navsim import BINDING, load_cohort
from score_pack import read as read_bytes


def compute(job):
    role, idx, name, case, original, verify = job
    raw = lzma.decompress(read_bytes(Path(case["cache_v2"])))
    motions = {}
    restore = []
    for plan in original:
        restore.append(motions.setdefault(plan.tobytes(),len(motions)))
    keys = list(motions)
    unique = np.frombuffer(b"".join(keys), dtype=original.dtype).reshape(len(keys), 8, 3)
    values, states, _, cache = engine.reactive(raw, unique)
    if (cache.log_name != case["log_name"] or not np.isfinite(states).all() or
            values.shape != (len(unique), len(engine.V2_METRICS)) or not np.isfinite(values).all() or
            np.any((values<0)|(values>1))):
        raise ValueError(f"Invalid source replay for {role}/{name}")
    delta = 0.
    if verify:
        probe = np.unique([0,len(unique)-1])[::-1]
        check,_,_,_ = engine.reactive(raw, unique[probe])
        delta = float(np.abs(check-values[probe]).max())
        if delta > 1e-7:
            raise RuntimeError(f"Reactive score is order dependent {name}: {delta}")
    return role, idx, name, values[restore], len(unique), delta


def file_paths(out, role, i):
    p = out / role / f"{i:04}.npz"
    return p,p.with_suffix(".json")


def run(phase, workers, role, start, stop):
    out=ROOT/("reactive-smoke" if phase=="smoke" else "reactive")
    out.mkdir(parents=True,exist_ok=True)
    root = ROOT/"freeze.json"
    lock = read(root)
    if any(bind(Path(lock[k]["path"])) != lock[k] for k in ("contract","prior_negative_gate","role_source")):
        raise ValueError("Source enrollment or the old negative gate changed")
    pool_root=TASK.parents[1]/"compute-pool"
    sys.path.insert(0,str(pool_root))
    from poollib.monitor import progress

    phases = {"smoke":[("A",0,2)], "pilot":[("A",0,PILOT),("B",0,PILOT)],
              "part":[(role,start,stop)]}
    ranges=phases[phase]
    if any(start < 0 or stop <= start for _,start,stop in ranges):
        raise ValueError("Invalid source slice")
    metrics = np.array(engine.V2_METRICS)
    world=load_cohort(BINDING.read_bytes(),"TRAIN")
    engine.initialize(out, "navhard")
    traffic=type(engine.settings[3]).__name__
    if "IDM" not in traffic:
        raise ValueError("This replay must use the released reactive background policy")
    anchors=[]
    todo=[]
    for name,lo,hi in ranges:
        folder=ROOT/name
        source=read(folder/"source.json")
        f=folder/"source.npz"
        if source["frozen"]!=sha(root) or bind(f)!=source["source"] or hi>source["frames"]:
            raise ValueError(f"Unbound source replay slice {name}")
        with np.load(f,allow_pickle=False) as bundle:
            tokens=bundle["tokens"]
            poses=bundle["poses"]
        for i in range(lo,hi):
            key=str(tokens[i])
            if key!=lock["membership"][name]["tokens"][i]:
                raise ValueError("Changed frozen source scene order")
            a,m=file_paths(out,name,i)
            if m.exists():
                row=read(m)
                if (row["source_sha256"] != source["source"]["sha256"] or row["token"]!=key or
                        row["output_sha256"]!=sha(a)):
                    raise ValueError(f"Unusable earlier native replay {m}")
            else:
                todo.append((name,i,key,world[key],poses[i],i==lo))
            anchors.append((m,key))
    # Mixed A/B submit order produces evidence in both cohorts early.
    todo.sort(key=lambda job:(job[1],job[0]))
    start_time=monotonic()
    with ProcessPoolExecutor(workers,mp_context=multiprocessing.get_context("fork")) as executor:
        futures=[executor.submit(compute, job) for job in todo]
        for j,task in enumerate(as_completed(futures)):
            name, i, key, values, physical, error = task.result()
            a,m=file_paths(out,name,i)
            m.parent.mkdir(exist_ok=True)
            pending=a.with_suffix(".pending.npz")
            np.savez(pending,values=values,metrics=metrics)
            pending.replace(a)
            source=read(ROOT/name/"source.json")["source"]["sha256"]
            once(m,{"token":key,"source_sha256":source,"output_sha256":sha(a),
                    "unique_commands":physical,"order_error":error})
            if os.getenv("COMPUTE_POOL_RUN_DIR") and ((j+1)%8==0 or j+1==len(todo)):
                progress(len(anchors)-len(todo)+j+1,len(anchors),"TRAIN paired IDM response")
            if j<2 or (j+1)%16==0:
                print(f"{phase}: accepted {j+1}/{len(todo)} new source frames",flush=True)
    result={"status":"REACTIVE_CHOICE_REAL_SOURCE_ACCEPTED","traffic":traffic,"phase":phase,
            "freeze_sha256":sha(root),"ranges":ranges,"metrics":metrics.tolist(),"scenes":len(anchors),
            "unique_commands":sum(read(p)["unique_commands"] for p,_ in anchors),
            "max_reversed_error":max(read(p)["order_error"] for p,_ in anchors),
            "seconds":monotonic()-start_time,"receipt_hashes":{key:sha(p) for p,key in anchors}}
    name=phase if phase!="part" else f"{role}-{start:04}-{stop:04}"
    once(out/f"{name}.json",result)
    print(name,result["scenes"],result["unique_commands"],result["seconds"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=("smoke","pilot","part"))
    p.add_argument("--workers",type=int,default=20)
    p.add_argument("--role",choices=("A","B","C"))
    p.add_argument("--start",type=int)
    p.add_argument("--stop",type=int)
    a=p.parse_args()
    run(a.phase,a.workers,a.role,a.start,a.stop)

"""Build only the pre-enrolled source C scenes if the shared full menu has not landed."""

import argparse
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
import torch

from source_panel import ARMS, MENU, ROOT, TASK, bind, once, read, sha

sys.path.insert(0, str(TASK/"src/edge_evening"))
from capture import inputs
from menu import Menu, NAMES


OUT=ROOT/"C"


def atomic_npz(path, **payload):
    temporary=path.with_suffix(".pending.npz")
    np.savez(temporary,**payload)
    temporary.replace(path)


def sample(rows, mapped, aux, model):
    plans, context = [], []
    with torch.inference_mode():
        for i in range(0,len(rows),32):
            j=rows[i:i+32]
            bits=mapped.gather(j)
            acts,desc=model(bits["z"],bits["query"],torch.from_numpy(aux[j]))
            plans.append(acts[:,[NAMES.index(k) for k in ARMS]].numpy())
            context.append(desc.numpy())
    return np.concatenate(plans),np.concatenate(context)


def preflight(model):
    mapping,aux,_,_=inputs("fit")
    roster=read(ROOT/"freeze.json")["membership"]["A"]["tokens"][:4]
    index={token:j for j,token in enumerate(mapping.tokens)}
    positions=np.array([index[t] for t in roster])
    local,state=sample(positions,mapping,aux,model)
    source=MENU/"fit"
    meta=read(source/"complete.json")
    if (meta["weights"]!=model.digests or sha(source/"commands.npz")!=meta["commands_sha256"] or
            sha(source/"context.npy")!=meta["context_sha256"]):
        raise ValueError("Wrong shared source policy identity")
    with np.load(source/"commands.npz",allow_pickle=False) as data:
        index={t:j for j,t in enumerate(data["tokens"].astype(str))}
        command_ix=np.array([index[t] for t in roster])
        reference=data["poses"][command_ix][:,[meta["arms"].index(k) for k in ARMS]]
    old=np.load(source/"context.npy",mmap_mode="r",allow_pickle=False)[command_ix]
    spatial=float(np.linalg.norm(np.asarray(local-reference)[...,:2],axis=-1).max())
    feature=float(np.abs(state-old).max())
    if spatial>.03 or feature>.02:
        raise ValueError(f"CPU/Pure native 16 PPU shared menu mismatch {spatial}m / {feature}")
    return {"tokens":roster,"max_xy_m":spatial,"max_context_abs":feature}


def capture():
    if not read(ROOT/"pilot-opportunity.json")["opportunity_gate_passed"]:
        raise ValueError("Source opportunity gate did not pass")
    lock=read(ROOT/"freeze.json")
    roster=np.array(lock["membership"]["C"]["tokens"])
    sessions=np.array(lock["membership"]["C"]["sessions"])
    model=Menu()
    parity=preflight(model)
    mapping,aux,binding,_=inputs("confirm")
    candidates={t:i for i,t in enumerate(mapping.tokens)}
    ids=np.array([candidates[t] for t in roster])
    poses, context=sample(ids,mapping,aux,model)
    if (poses.shape!=(len(roster),len(ARMS),8,3) or context.shape!=(len(roster),441) or
            not np.isfinite(poses).all() or not np.isfinite(context).all()):
        raise ValueError("Invalid independent source C forecast")
    OUT.mkdir(exist_ok=True)
    f=OUT/"commands.npz"
    if f.exists():
        with np.load(f,allow_pickle=False) as d:
            if (not np.array_equal(d["poses"],poses) or not np.array_equal(d["tokens"],roster) or
                    not np.array_equal(d["context"],context)):
                raise ValueError("Non-identical replay of independent source C")
    else:
        atomic_npz(f,tokens=roster,sessions=sessions,poses=poses,context=context,
                   candidate_ids=np.broadcast_to(np.array(ARMS),(len(roster),len(ARMS))))
    once(OUT/"commands.json",{"status":"SOURCE_C_EXACT_ENROLLED_MENU", "commands":bind(f),
                              "source":bind(ROOT/"freeze.json"),"weight_hashes":model.digests,
                              "causal_binding":binding,"fit_cpu_gpu_parity":parity,
                              "recordings":len(np.unique(sessions))})
    print("source C physically captured",len(roster),flush=True)


def score(protocol, workers):
    source=OUT/"commands.npz"
    frozen=read(OUT/"commands.json")
    if frozen["commands"]!=bind(source):
        raise ValueError("Independent C trajectories changed before scoring")
    destination=OUT/f"native-{protocol}"
    if not (destination/"complete.json").exists():
        command=[sys.executable,"-Bu",str(TASK/"src/score_candidates.py"),"--split","TRAIN","--protocol",protocol,
                 "--input",str(source),"--workers",str(workers),"--batch-size",str(len(ARMS)),"--verify-per-scene","1"]
        with TemporaryDirectory(dir=OUT) as folder:
            p=Path(folder)/"results"
            subprocess.run([*command,"--output",str(p)],check=True,
                           env={**os.environ,"OMP_NUM_THREADS":"1","OPENBLAS_NUM_THREADS":"1",
                                "MKL_NUM_THREADS":"1"},cwd=TASK)
            p.rename(destination)
    baseline=read(destination/"complete.json")
    if (baseline["input_sha256"]!=sha(source) or
            baseline["files_sha256"]["metrics.npy"]!=sha(destination/"metrics.npy")):
        raise ValueError("Native source C score artifact does not bind the actual actions")
    with np.load(source,allow_pickle=False) as f:
        if (not np.array_equal(np.load(destination/"tokens.npy",allow_pickle=False),f["tokens"]) or
                not np.array_equal(np.load(destination/"candidate_ids.npy",allow_pickle=False),f["candidate_ids"])):
            raise ValueError("Native score changed C action or scene order")
    print("source C logged native scored",protocol,baseline["verified"],flush=True)


def finalize():
    if (OUT/"source.json").is_file():
        raise ValueError("Source C was already published; its audit must remain intact")
    commands=OUT/"commands.npz"
    rows={}
    payload={}
    evidence=[bind(OUT/"commands.json")]
    with np.load(commands,allow_pickle=False) as f:
        payload={k:f[k] for k in ("tokens","sessions","poses","context")}
        candidate_ids=f["candidate_ids"]
    for protocol in ("v1","v2"):
        where=OUT/f"native-{protocol}"
        proof=where/"complete.json"
        d=read(proof)
        metric=where/"metrics.npy"
        if (d["input_sha256"]!=sha(commands) or d["files_sha256"]["metrics.npy"]!=sha(metric) or
                not np.array_equal(candidate_ids,np.load(where/"candidate_ids.npy",allow_pickle=False)) or
                not np.array_equal(payload["tokens"],np.load(where/"tokens.npy",allow_pickle=False))):
            raise ValueError("Changed native C score pack")
        rows[protocol]=np.load(metric,allow_pickle=False).astype(np.float64)
        metric_name="score" if protocol=="v1" else "score_no_ec"
        payload["log_"+protocol]=100*rows[protocol][:,:,d["metric_names"].index(metric_name)]
        if protocol=="v2":
            payload["metric_names"]=np.array(d["metric_names"])
            payload["log_metrics"]=rows[protocol]
        evidence.append(bind(proof))
    target=OUT/"source.npz"
    atomic_npz(target,**payload)
    once(OUT/"source.json",{"frozen":sha(ROOT/"freeze.json"),"inputs":evidence,"source":bind(target),
                            "frames":len(payload["tokens"]),"recordings":len(np.unique(payload["sessions"]))})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=("capture","v1","v2","finalize"))
    p.add_argument("--workers",type=int,default=20)
    o=p.parse_args()
    torch.set_num_threads(1)
    if o.phase=="capture":
        capture()
    elif o.phase=="finalize":
        finalize()
    else:
        score(o.phase,o.workers)

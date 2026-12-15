"""Emit the frozen physical NavHard menu from accepted causal features without waiting for a GPU."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
import os
from pathlib import Path
import sys

for key in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ[key]="1"

import numpy as np
import torch

from confirmation_source import ARMS, MENU, ROOT, TASK, Menu, atomic_npz, inputs, preflight, sample
from source_panel import bind, once, read, sha

import formal


SPLIT="NAVHARD"
SHADOW=ROOT/"formal-cpu-menu"
CAUSAL=TASK/"runtime/edge-full-controls/benchmark-v1/NAVHARD/sft-g2/input-binding.json"


def work(rank, total):
    torch.set_num_threads(1)
    pool,aux,binding,roster=inputs(SPLIT)
    if binding!=sha(CAUSAL) or len(roster)!=5912:
        raise ValueError("Causal NavHard observation roster changed")
    selected=np.array_split(roster,total)[rank]
    folder=SHADOW/SPLIT
    f=folder/f"part-{rank:02}.npz"
    proof=f.with_suffix(".json")
    weight=read(MENU/"fit/complete.json")["weights"]
    if proof.exists():
        old=read(proof)
        if old["file"]!=bind(f) or old["weight_hashes"]!=weight or old["causal_binding"]!=binding:
            raise ValueError("Unreusable earlier causal command partition")
    else:
        model=Menu()
        if model.digests!=weight:
            raise ValueError("Changed physical policy weight set")
        xyz, ctx=sample(selected,pool,aux,model)
        atomic_npz(f,tokens=pool.tokens[selected],rows=selected,poses=xyz,context=ctx)
        once(proof,{"file":bind(f),"causal_binding":binding,"weight_hashes":weight})
    return f


def export(workers):
    confirmation=read(ROOT/"confirm.json")
    if confirmation["design"]!=bind(ROOT/"design.json"):
        raise ValueError("The design and C policy must match before loading NavHard inputs")
    if (MENU/SPLIT/"complete.json").exists():
        formal.export(SPLIT)
        return
    target=SHADOW/SPLIT
    target.mkdir(parents=True,exist_ok=True)
    fit=SHADOW/"fit"
    try:
        fit.symlink_to(MENU/"fit",target_is_directory=True)
    except FileExistsError:
        pass
    if fit.resolve()!=(MENU/"fit").resolve():
        raise ValueError("The CPU menu must bind the original shared fit weight proof")
    if not (target/"complete.json").exists():
        parity=preflight(Menu())
        with ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context("fork")) as pool:
            paths=list(pool.map(work,range(workers),[workers]*workers))
        arrays={name:[] for name in ("tokens","rows","poses","context")}
        weight=read(MENU/"fit/complete.json")["weights"]
        for path in paths:
            proof=read(path.with_suffix(".json"))
            if proof["file"]!=bind(path) or proof["weight_hashes"]!=weight or proof["causal_binding"]!=sha(CAUSAL):
                raise ValueError("Missing CPU action and context binding")
            with np.load(path,allow_pickle=False) as data:
                for k in arrays:
                    arrays[k].append(data[k])
        bundle={k:np.concatenate(v) for k,v in arrays.items()}
        commands, context=target/"commands.npz",target/"context.npy"
        if not np.array_equal(bundle["rows"],np.arange(5912)) or len(set(bundle["tokens"]))!=5912:
            raise ValueError("The alternate exporter dropped or duplicated NavHard requests")
        atomic_npz(commands,tokens=bundle["tokens"],poses=bundle["poses"])
        np.save(context,bundle["context"],allow_pickle=False)
        once(target/"complete.json",{"status":"FROZEN_PHYSICAL_MENU_FROM_EXACT_CAUSAL_FEATURES",
                                     "arms":list(ARMS),"weights":weight,"commands_sha256":sha(commands),
                                     "context_sha256":sha(context),"rows":5912,"causal":bind(CAUSAL),
                                     "cpu_ppu_parity_on_source":parity,"partitions":[bind(x) for x in paths]})
    formal.MENU=SHADOW
    formal.export(SPLIT)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers",type=int,default=4)
    a=p.parse_args()
    torch.set_num_threads(1)
    export(a.workers)

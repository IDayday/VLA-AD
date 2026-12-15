"""True source logged and IDM replays of the eight chosen complete trajectories."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

for name in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMBA_NUM_THREADS"):
    os.environ[name]="1"

import numpy as np

from navhard_selector_expand_recover import one_or_record
from navhard_six_drivor_source_native import TASK,atomic_file,bind,read,unchanged

ROOT=TASK/"runtime/edge-target-explore/navhard-two-scorer-factorial"


def initialize(directory):
    import score_policies
    score_policies.initialize(directory,"navhard")


def run(role):
    folder=ROOT/role
    commanded=read(folder/"commands.json")
    bank=folder/"commands.npz"
    if commanded["commands"]!=bind(bank):
        raise ValueError("The actual frozen source commands changed")
    with np.load(bank,allow_pickle=False) as inputs:
        tokens,choices=inputs["tokens"],inputs["poses"]
    result=folder/"logged-v1"
    if not result.exists():
        with TemporaryDirectory(dir=folder) as tmp:
            child=Path(tmp)/"native"
            subprocess.run([sys.executable,"-Bu","src/score_candidates.py","--protocol","v1","--split","TRAIN","--input",str(bank),
                            "--workers",str(min(12,len(os.sched_getaffinity(0)))),"--batch-size","8",
                            "--verify-per-scene","2","--output",str(child)],cwd=TASK,check=True)
            child.rename(result)
    check=read(result/"complete.json")
    if check["input_sha256"]!=bind(bank)["sha256"] or check["verified"]!=2*len(tokens):
        raise ValueError("v1 scorer did not validate the aligned complete actual commands")
    native=100*np.load(result/"metrics.npy",allow_pickle=False)[:,:,check["metric_names"].index("score")]
    from score_navsim import BINDING,load_cohort
    recorded=load_cohort(BINDING.read_bytes(),"TRAIN")
    pairs=[(t,recorded[t],p) for t,p in zip(tokens,choices,strict=True)]
    with ProcessPoolExecutor(max_workers=min(10,len(os.sched_getaffinity(0))),mp_context=multiprocessing.get_context("spawn"),
                             initializer=initialize,initargs=(folder,)) as pool:
        idm=list(pool.map(one_or_record,pairs,chunksize=2))
    output=folder/"actual-source-native.npz"
    atomic_file(output,lambda f:np.savez(f,tokens=tokens,v1=native,idm=np.stack([x[0] for x in idm])))
    unsupported={k:i[2] for k,i in zip(tokens.tolist(),idm,strict=True) if i[2]}
    unchanged(folder/"native-accepted.json",{"forecast":bind(folder/"commands.json"),"scores":bind(output),
                 "official_v1":bind(result/"complete.json"),"source_IDM_raw_route_failures":unsupported,
                 "old_true_IDM_environment_reused":True,"actual_variants":choices.shape[1]})
    print(role,len(tokens),unsupported,flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("role",choices=("B","C"))
    run(cli.parse_args().role)

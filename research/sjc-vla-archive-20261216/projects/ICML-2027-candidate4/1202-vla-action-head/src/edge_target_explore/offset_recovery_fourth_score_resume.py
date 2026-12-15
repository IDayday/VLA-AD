"""Recover native fourth-action reactive scoring with isolated per-process engines."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
import os
from pathlib import Path

for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMBA_NUM_THREADS"):
    os.environ[key]="1"

import numpy as np
from navhard_selector_expand_recover import one_or_record
from navhard_six_drivor_source_native import TASK,atomic_file,bind,read,unchanged

ROOT=TASK/"runtime/edge-target-explore/navhard-offset-recovery-four"


def configure(directory):
    import score_policies
    score_policies.initialize(directory,"navhard")


def reactive(root, engineering=False):
    signed=root/"native-fourth-idm.json"
    if signed.exists() and not engineering:
        return
    forecast=root/"natural-fourth-command.npz"
    authorized=read(root/"natural-fourth-forecast.json")
    if bind(forecast)!=authorized["forecast"]:
        raise ValueError("The physically emitted forecast differs from the original task")
    with np.load(forecast,allow_pickle=False) as data:
        tokens,poses=data["tokens"],data["poses"]
    from score_navsim import BINDING,load_cohort
    world=load_cohort(BINDING.read_bytes(),"TRAIN")
    inputs=[(t,world[t],p) for t,p in zip(tokens,poses,strict=True)]
    context=multiprocessing.get_context("spawn")
    workers=min(8,len(os.sched_getaffinity(0)),len(inputs))
    with ProcessPoolExecutor(max_workers=workers,mp_context=context,initializer=configure,initargs=(root,)) as pool:
        output=list(pool.map(one_or_record,inputs,chunksize=3))
    values=np.asarray([row[0][0] for row in output])
    missing={t:row[2] for t,row in zip(tokens.tolist(),output,strict=True) if row[2]}
    if engineering:
        earlier=read(signed)
        with np.load(TASK/earlier["labels"]["path"],allow_pickle=False) as evidence:
            if not np.array_equal(evidence["tokens"],tokens) or not np.array_equal(evidence["idm"],values,equal_nan=True):
                raise ValueError("Independent native workers did not match the genuine singleton engineering reference")
        unchanged(root/"isolated-reactive-worker-parity.json",{"engine":bind(Path(__file__)),"unchanged_trajectory_bank":bind(forecast),
                 "original_native_singletons":bind(signed),"bitwise_native_parity_count":len(values)})
    else:
        physical=root/"natural-fourth-reactive.npz"
        atomic_file(physical,lambda f:np.savez(f,tokens=tokens,idm=values))
        unchanged(signed,{"commands":bind(forecast),"labels":bind(physical),"rows":len(tokens),
                   "fixed_reactive_engine_source":bind(Path(__file__)),"worker_start":"spawn",
                   "actual_original_log_route_key_errors":missing,"rejected_IDM_is_missing_not_a_zero_label":True})
    print(root,len(values),len(missing),flush=True)


def score(role):
    root=ROOT/role
    reactive(root)
    # Keep the already accepted v1 singleton-parity and join exactly the same forecast.
    from offset_recovery_fourth_source import score as original
    original(root)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("role",choices=("engineering","fit","design","confirm"))
    role=p.parse_args().role
    if role=="engineering":
        reactive(ROOT/role,engineering=True)
    else:
        score(role)

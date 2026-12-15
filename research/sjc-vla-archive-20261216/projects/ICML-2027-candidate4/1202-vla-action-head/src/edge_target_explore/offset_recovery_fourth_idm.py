"""Replay the exact archived natural fourth command in the isolated native IDM runtime."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
import os
from pathlib import Path

import numpy as np

from navhard_selector_expand_recover import one_or_record
from navhard_six_drivor_source_native import atomic_file,bind,read,unchanged


def run(root):
    source = root/"natural-fourth-command.npz"
    lock=read(root/"natural-fourth-forecast.json")
    if bind(source)!=lock["forecast"]:
        raise ValueError("The actual natural fourth trajectory archive changed")
    with np.load(source,allow_pickle=False) as payload:
        tokens,commands=payload["tokens"],payload["poses"]
    import score_policies as evaluator
    from score_navsim import BINDING,load_cohort
    records=load_cohort(BINDING.read_bytes(),"TRAIN")
    evaluator.initialize(root,"navhard")
    planned=[(token,records[token],plan) for token,plan in zip(tokens,commands,strict=True)]
    if len(planned)<=8:
        output=list(map(one_or_record,planned))
    else:
        with ProcessPoolExecutor(max_workers=min(12,len(os.sched_getaffinity(0))),mp_context=multiprocessing.get_context("fork")) as workers:
            output=list(workers.map(one_or_record,planned,chunksize=4))
    result=np.asarray([a[0][0] for a in output])
    failed={t:a[2] for t,a in zip(tokens.tolist(),output,strict=True) if a[2]}
    labels=root/"natural-fourth-reactive.npz"
    atomic_file(labels,lambda f:np.savez(f,tokens=tokens,idm=result))
    unchanged(root/"native-fourth-idm.json",{"commands":bind(source),"labels":bind(labels),"rows":len(tokens),
              "fixed_reactive_engine_source":bind(Path(__file__)),"actual_original_log_route_key_errors":failed,
              "rejected_IDM_is_missing_not_a_zero_label":True})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    run(p.parse_args().root)

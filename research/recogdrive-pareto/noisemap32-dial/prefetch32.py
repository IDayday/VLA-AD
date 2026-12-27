"""Warm the OS page cache ahead of running learners using existing feature files.

This process reads the original per-token files only. It creates no feature
dataset, model, simulator responses, or training examples.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import json
import os
from pathlib import Path
import time

import numpy as np
from feed32 import Plan
from queue32 import read_progress, save

p = argparse.ArgumentParser()
p.add_argument("--out",type=Path,required=True)
p.add_argument("--arms",required=True)
p.add_argument("--workers",type=int,default=8)
p.add_argument("--ahead",type=int,default=16)
a = p.parse_args()
plan = Plan(901931)
tokens = np.load(Path(os.environ["NAV8"])/"tokens.npy",mmap_mode="r")
source = Path(os.environ["TRAIN_FEATURES"])
seen, pending = set(), {}
counts = dict(files_read=0,bytes_read=0,errors={})

@lru_cache(2)
def epoch(index):
    return plan.epoch(index)

def read(row):
    token = str(tokens[row])
    total = 0
    with (source/token[:2]/(token+".pt")).open("rb") as f:
        while data := f.read(4*1024*1024):
            total += len(data)
    return total

with ThreadPoolExecutor(a.workers) as pool:
    while True:
        steps = []
        for arm in a.arms:
            folder = a.out/"seed901931/training"/arm
            records = sorted((folder/"records").glob("epoch*"))
            files = sorted(records[-1].glob("step*.json")) if records else []
            step = read_progress(files[-1]).get("step",0) if files else 0
            steps.append(step)
            for upcoming in range(step,min(step+a.ahead,plan.steps)):
                e,j = divmod(upcoming,plan.per_epoch)
                for r in epoch(e)[j]:
                    row = int(r)
                    if row not in seen and row not in pending:
                        pending[row] = pool.submit(read,row)
        for row,job in list(pending.items()):
            if not job.done():
                continue
            try:
                counts["bytes_read"] += job.result()
                counts["files_read"] += 1
                seen.add(row)
            except OSError as exc:
                key = type(exc).__name__
                counts["errors"][key] = counts["errors"].get(key,0)+1
            del pending[row]
        save(a.out/"prefetch-progress.json",dict(**counts,pending=len(pending),
              learner_steps=steps,ahead=a.ahead,workers=a.workers,time=time.time()))
        if all(step>=plan.steps for step in steps) and not pending:
            break
        time.sleep(2)

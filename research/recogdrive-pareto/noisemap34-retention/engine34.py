"""R34 private simulator and common routines. No changes to running R32/R33."""
import gzip
import json
import os
from pathlib import Path
import numpy as np
from retention34 import motion


def root():
    return Path(os.environ["OUT34"])


def put(f, d):
    f = Path(f)
    f.parent.mkdir(parents=True,exist_ok=True)
    p = f.with_name(f.name+f".{os.getpid()}.tmp")
    b = (json.dumps(d,allow_nan=False,separators=(",",":"))+"\n").encode()
    p.write_bytes(gzip.compress(b,mtime=0) if f.suffix==".gz" else b)
    p.replace(f)


def save_array(f, **arrays):
    f.parent.mkdir(parents=True,exist_ok=True)
    tmp = f.with_name(f.name+f".{os.getpid()}.tmp")
    with tmp.open("wb") as h:
        np.savez(h,**arrays)
    tmp.replace(f)


def score34(item):
    import sim32
    y = sim32.score(item)
    # Same process, same PDM rollout. Index 0 is the original reference.
    tracked = sim32.replay.tr.sim.latest[1:]
    return np.column_stack((y,motion(tracked)))


def d0rows():
    from feed32 import design
    from eval32 import panel_rows
    # Train-only eligibility. No features or outputs from either evaluation panel.
    rows = np.flatnonzero(design("split")==0)
    held = np.union1d(panel_rows("dev"),panel_rows("extra"))
    return np.setdiff1d(rows,held)


def ckpt(arm, epoch, seed=901931):
    if arm in ("G1","G2") or (arm=="G0" and seed!=901931):
        return root()/f"private/seed{seed}/training/{arm}/epoch{epoch:02}.ckpt"
    from panels import checkpoint
    return checkpoint("E" if arm=="G0" else arm,epoch)


def selected(arm, epoch, seed=901931):
    import torch
    from train32 import restore_model
    a=restore_model("E")
    if arm!="D0":
        w=torch.load(ckpt(arm,epoch,seed),map_location="cpu",weights_only=True)
        # Keep frozen D0. Public epoch snapshots intentionally omit old_policy.
        a.load_state_dict({k.removeprefix("agent."):v for k,v in w["state_dict"].items()},
                          strict=False)
    return a


def tape(rows, stream):
    # train32.draws uses a different, nonnegative stream below 2**62.
    return np.asarray(rows,dtype=np.int64) + np.int64(2**62 + stream*2**30)


def batch_scores(part):
    return np.stack([job.result() for job in part.sims])


def times():
    return dict(input_wait=0.,rollout_and_submit=0.)


def cpu_pool(n):
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context
    import sim32
    return ProcessPoolExecutor(max_workers=n,mp_context=get_context("spawn"),
                               initializer=sim32.init_cpu)


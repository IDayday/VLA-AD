"""Check real first outputs rather than inferring scientific progress from a live process."""
from pathlib import Path
import sys

import numpy as np

from dispatch_workflows_v2 import ROOT, POOL, TASKS, read, ref, save, stamp

OUT=ROOT/"engineering/early_formal_outputs"


def wpath(x):
    return Path(str(x).replace("{workspace}",str(ROOT.parent.parent)))


def check(name):
    p=OUT/(name+".json")
    if p.is_file():
        return
    task=read(TASKS/(name+".json"))
    args=task["argv"]
    assert args[4]=="launch"
    bank=wpath(args[5])
    output=wpath(args[6])
    meta=read(bank)
    k=meta["K"]+1
    processes=int(args[args.index("--processes")+1])
    shard=int(args[args.index("--shard")+1])
    shards=int(args[args.index("--shards")+1])
    width=16*processes
    rows=[]
    for rank in range(shard*width,(shard+1)*width):
        folder=output/f"rank{rank:04d}"
        source=next(folder.glob("*.npz"),None)
        if source is None:
            continue
        with np.load(source,allow_pickle=False) as a:
            i=int(a["index"])
            assert i%(width*shards)==rank
            assert a["trajectories"].shape==(k,1,8,3)
            assert a["components"].shape==(k,1,6)
            assert a["terms"].shape==(k,1,3)
            assert a["conditional_marginal"].shape==(k,1)
            assert all(np.isfinite(v).all() for v in a.values())
            assert (a["conditional_marginal"][0]==0).all()
        rows.append(dict(rank=rank,index=i,artifact=str(source)))
    if len(rows)<width//2:
        return
    save(p,dict(status="PASS_B23_EARLY_S0_ACTUAL_ROWS",time=stamp(),task=name,bank=ref(bank),
          K=meta["K"],verified_ranks=len(rows),expected_ranks=width,observed_axes=[k,1,8,3],rows=rows))


def check_training(name):
    path=OUT/(name+".json")
    if path.exists():
        return
    task=read(TASKS/(name+".json"))
    argv=task["argv"]
    config=wpath(argv[argv.index("--config")+1])
    cfg=read(config)
    run=Path(cfg["workflow_root"])/"runs"/cfg["name"]/"formal"
    running=sorted(run.glob("epoch*/LIVE.json"))
    assert running
    observation=read(running[-1])
    assert 0<observation["step"]<=observation["total"]==1024
    assert observation["calls"]==3
    assert np.isfinite([float(observation[k]) for k in ("loss","gradient","learning_rate")]).all()
    save(path,dict(status="PASS_B23_FIRST_FINITE_A_UPDATES",time=stamp(),task=name,K=cfg["K"],
        observation=observation,scope="formal",source=str(running[-1]),own_feedback=ref(cfg["behavior_teacher"])))


if __name__=="__main__":
    (check_training if "_A_v" in sys.argv[1] else check)(sys.argv[1])

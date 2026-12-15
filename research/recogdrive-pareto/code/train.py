"""Local torchrun entry. Never submits a cluster job. See docs/reproduction.md."""

import argparse
import json
import hashlib
import os
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parent
sys.path[:0] = [
    str(BASE / d) for d in ("src", "whole15", "wait15", "b14", "unity14", "seek93")
]
from spec import config


def inputs(tag):
    required = ["METRIC_ROOT", "TRAIN_FEATURES", "TEST_FEATURES"]
    required += ["E170_CKPT"] if tag == "e170" else ["IL_CKPT", "C2_CKPT"]
    files = {k: Path(os.environ[k]) for k in required}
    for key, p in files.items():
        if not p.is_absolute() or not (
            p.is_file() if key.endswith("_CKPT") else p.is_dir()
        ):
            raise ValueError("Provide an existing absolute path for " + key)
    paths = [BASE / "meta/train103.json", BASE / "meta/test_s0.json"]
    a, b = [json.loads(p.read_text()) for p in paths]
    xs, ys = [{i["token"] for i in rows} for rows in (a, b)]
    assert len(a) == len(xs) == 103288 and len(b) == len(ys) == 12146 and not xs & ys
    u, v = [{r["log"].rsplit("_", 2)[0] for r in rows} for rows in (a, b)]
    assert not u & v and len(u) == 162 and len(v) == 44
    assert all(len(r["gt"]) == 8 for r in a)
    assert all({"feature_id", "seed"} <= r.keys() for r in b)
    return dict(
        config(tag),
        paths={k: str(p) for k, p in files.items()},
        manifests={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
    )


def run(tag, inspect):
    # Import after setting the search path, so workers receive the same planner and scorer.
    import train_joint as early
    import train_wait15 as fast
    from model import torch, dist
    from datetime import timedelta

    if inspect:
        print("Loaded joint loss, CPU scorer and asynchronous training loop.", tag)
        return
    rank = int(os.environ["LOCAL_RANK"])
    assert (
        rank == int(os.environ["RANK"])
        and torch.cuda.device_count() == int(os.environ["WORLD_SIZE"]) == 16
    )
    torch.cuda.set_device(rank)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    dist.init_process_group("nccl", timeout=timedelta(minutes=30))
    try:
        dest = BASE / "whole15/runs" / tag
        if rank == 0:
            cfg = inputs(tag)
            dest.mkdir(parents=True, exist_ok=True)
            for path in [
                dest / "experiment.json",
                BASE / "whole15" / (tag + "-lock.json"),
            ]:
                if path.exists():
                    assert json.loads(path.read_text()) == cfg, (
                        "Use an isolated checkout for different inputs"
                    )
                else:
                    early.c.write(path, cfg)
        dist.barrier()
        dev = torch.device("cuda", rank)
        if (dest / "PAUSE").exists():
            return
        # Five steps in the eager loop. The local head starts affecting rewards on step 5.
        resume = dest / "resume.pt"
        step = 0
        if resume.exists():
            step = torch.load(resume, weights_only=True, map_location="cpu")["step"]
        if step < 5:
            early.run(rank, dev, tag)
            dist.barrier()
            if (dest / "PAUSE").exists():
                return
        fast.run(rank, dev, tag)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("route", choices=["e170", "public"])
    ap.add_argument("--check-imports", action="store_true")
    args = ap.parse_args()
    run(args.route, args.check_imports)

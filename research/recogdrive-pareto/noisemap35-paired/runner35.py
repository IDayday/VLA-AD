"""R35 matched rollouts. All per-row data stay under OUT35/private.

Example: python runner35.py --arm E --shard 0 --shards 2 --workers 2
An OUT35/YIELD file requests a clean pause at a saved boundary (exit 75).
Use the same arguments to resume. Do not overlap shard layouts on a live arm.
"""
import argparse
import fcntl
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys

import numpy as np

from sampler35 import REQUESTS, KEYS, LAWS, deploy, train_laws, combine, runtime, factors

P = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(P / folder) for folder in (
    "noisemap34-retention", "noisemap33-replay", "noisemap32-dial", "noisemap28-research")]
EPOCH = {"D0": 0, "E": 20}


def row_path(root, arm, row):
    return Path(root) / "private" / "paired" / arm / f"{int(row)}.npz"


def cache(root, arm, row, key):
    return Path(root) / "private" / "raw" / arm / f"{int(row)}.{key}.npz"


def read(path):
    from io32 import retry_io
    def load():
        with np.load(path, allow_pickle=False) as f:
            return {k: f[k] for k in f.files}
    return retry_io(load)


def save(path, **values):
    from io32 import retry_io
    from engine34 import save_array
    retry_io(lambda: save_array(path, **values))


def make_deploy(a, rows):
    """One real R32 inference invocation per request/key, before training imports."""
    from engine34 import put
    import torch
    import eval32
    from feed32 import sample_input

    agent, _ = eval32.restore(a.ckpt)
    settings = runtime(agent.action_head)
    put(a.config, settings)
    with torch.inference_mode():
        for row in rows:
            if (a.root / "YIELD").exists():
                return
            path = cache(a.root, a.arm, row, "deploy")
            if not path.exists():
                save(path, **deploy(agent, sample_input(row), row, settings))


def make_train(a, rows):
    """One training actor, using the same epoch snapshot and the R34 runtime."""
    import torch
    gc = P / "noisemap20-stage2/grpo/code"
    sys.path[:0] = [str(p) for p in (gc / "pilot", gc, P / "noisemap20-stage2/p2-learning/code",
                                     P / "noisemap20-mf-online/code", P / "noisemap19-intent-v2")]
    os.environ["R32_TASK"] = "train"
    if os.environ.get("PROFILE34"):
        os.environ["R32_PROFILE"] = os.environ["PROFILE34"]
    import chain28
    import train32
    from engine34 import put
    from feed32 import sample_input
    from runtime32 import settings

    agent = train32.restore_model("E")
    snapshot = torch.load(a.ckpt, map_location="cpu", weights_only=True)
    # R32 omits its frozen old_policy and behavior_policy from exported epochs.
    state = {k.removeprefix("agent."): v for k, v in snapshot["state_dict"].items()}
    missing, unexpected = agent.load_state_dict(state, strict=False)
    if unexpected or any(not k.startswith(("action_head.old_policy.",
                                          "action_head.behavior_policy.")) for k in missing):
        raise RuntimeError("adapt the stage-3 loader to the R32 actor snapshot")
    del state, snapshot
    deploy_cfg = json.loads(a.config.read_text())
    train_cfg = runtime(agent.action_head)
    profile = dict(settings(), graph_replay=False)
    train_cfg.update(training_floor=float(chain28.FLOOR),
                     fast_dit_forward=bool(profile.get("fast_dit_forward", False)))
    laws = {}
    for name in LAWS:
        floor, clip = factors(name, chain28.FLOOR, deploy_cfg["eval_floor"], deploy_cfg["eval_clip"])
        laws[name] = dict(floor=floor, innovation_clip=clip,
                          implementation="eval32.solve" if name == "deploy" else "chain28.sample")
    put(a.root / "public" / "settings" / (a.label + ".json"),
        dict(schema="r35-settings-v1", arm=a.arm, epoch=EPOCH[a.arm], seed=901931,
             shard=a.shard, shards=a.shards, requests=REQUESTS, keys=KEYS, laws=laws,
             deployment=deploy_cfg, training=train_cfg, progress="pairwise_pdm_baseline"))
    with torch.no_grad(), train32.execution_context(agent.action_head, profile):
        for row in rows:
            if (a.root / "YIELD").exists():
                return
            path = cache(a.root, a.arm, row, "plans")
            if not path.exists():
                batch = train_laws(agent, sample_input(row), row, deploy_cfg)
                batch["deploy"] = read(cache(a.root, a.arm, row, "deploy"))
                save(path, **combine(batch))


def generate(a, rows, phase):
    """Exit each model process before loading the other implementation."""
    import torch
    torch.set_num_threads(1)
    torch.manual_seed(350001)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if phase == "deploy":
        make_deploy(a, rows)
    else:
        make_train(a, rows)


def score_row(root, arm, row):
    from probe34 import score_plans
    data = read(cache(root, arm, row, "plans"))
    packs = []
    for j, law in enumerate(LAWS):
        dest = cache(root, arm, row, "score-" + law)
        if not dest.exists():
            # replay.sim calls pdm_score_batch_same_cache. Its final pairwise
            # normalization uses maximum(PDM reference progress, this proposal).
            # Each group keeps the R34 order: eight cruise then eight decelerate.
            pack = score_plans((row, data["plans"][j].reshape(16, 8, 3)))
            save(dest, **pack)
        packs.append(read(dest))
    fields = {k: np.stack([p[k] for p in packs]) for k in packs[0]}
    save(row_path(root, arm, row), row=row, keys=KEYS, requests=REQUESTS,
         laws=LAWS, **fields, **data)


def run(a):
    from engine34 import cpu_pool
    from panels import checkpoint
    import sim32
    from feed32 import design

    rows = read(a.panel)["rows"]
    if rows.ndim != 1 or rows.dtype.kind not in "iu" or len(np.unique(rows)) != len(rows):
        raise ValueError("panel requires unique integer global rows")
    split = design("split")
    if np.any((rows < 0) | (rows >= len(split))) or np.any(split[rows] != 0):
        raise ValueError("paired sampler restricted to training rows")
    rows = [int(row) for row in rows[a.shard::a.shards]
            if not row_path(a.root, a.arm, row).exists()][:a.max_rows]
    if not rows:
        return 0
    a.ckpt = a.ckpt or checkpoint(a.arm, EPOCH[a.arm])
    pending = [r for r in rows if not cache(a.root, a.arm, r, "plans").exists()]
    for phase in ("deploy", "train"):
        if not pending:
            break
        if (a.root / "YIELD").exists():
            return 75
        if (phase == "deploy" and a.config.exists() and
                all(cache(a.root, a.arm, r, "deploy").exists() for r in pending)):
            continue
        worker = mp.get_context("spawn").Process(target=generate, args=(a, pending, phase))
        worker.start()
        worker.join()
        if worker.exitcode:
            raise RuntimeError(f"{phase} exited {worker.exitcode}, resume after technical recovery")
        suffix = "deploy" if phase == "deploy" else "plans"
        if any(not cache(a.root, a.arm, r, suffix).exists() for r in pending):
            return 75
    if (a.root / "YIELD").exists():
        return 75
    # No model remains on the accelerator during the independent CPU replays.
    with cpu_pool(a.workers) as pool:
        for i in range(0, len(rows), a.workers):
            if (a.root / "YIELD").exists():
                return 75
            tasks = [pool.submit(score_row, a.root, a.arm, r) for r in rows[i:i+a.workers]]
            for t in tasks:
                t.result()
    print("DONE", a.label, "new_rows", len(rows))
    return 0


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", required=True, choices=tuple(EPOCH))
    parser.add_argument("--panel", type=Path)
    parser.add_argument("--ckpt", type=Path)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--max-rows", type=int, help="limit newly completed rows on this shard")
    a = parser.parse_args()
    if not 0 <= a.shard < a.shards or a.workers <= 0 or (a.max_rows is not None and a.max_rows <= 0):
        parser.error("need positive batch limits and 0 <= shard < shards")
    a.root = Path(os.environ["OUT35"])
    if not a.root.is_absolute() or a.root == Path("/"):
        parser.error("set OUT35 to a separate absolute private output directory")
    a.panel = a.panel or a.root / "private" / "panel.npz"
    a.label = f"{a.arm}-s{a.shard:03}-of-{a.shards:03}"
    a.config = a.root / "private" / "settings" / (a.label + ".json")
    a.config.parent.mkdir(parents=True, exist_ok=True)
    os.environ.pop("R32_PROFILE", None)
    os.environ["R32_TASK"] = "eval"
    with a.config.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return run(a)


if __name__ == "__main__":
    os.umask(0o077)
    raise SystemExit(cli())

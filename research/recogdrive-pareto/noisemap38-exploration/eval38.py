"""Original one-plan calls on separate keys. No simulator-conditioned inference."""
import argparse
import os
from pathlib import Path
from types import SimpleNamespace
import numpy as np

import eval32
from engine34 import put, save_array
from loss38 import ARMS
from panels import checkpoint, scores


def base(tier, seed, arm):
    return Path(os.environ["OUT38"])/tier/"online"/f"s{seed}"/arm


def counts(arr, old):
    """Log sums retain the six paired observations. Never select the best key."""
    rows, z, live = (arr[k] for k in ("row", "z", "live"))
    groups = np.unique(eval32.design("group"), return_inverse=True)[1].reshape(-1)[rows]
    data = eval32.fields(live, z[:, None])
    before = eval32.fields(old["live"], old["z"][:, None])
    for name in ("W90", "S90", "F", "NC", "DAC", "TTC", "comfort"):
        a, b = before[name] >= 1., data[name] >= 1.
        data.update({name+"_old": a, name+"_kept": a & b, name+"_lost": a & ~b,
                     name+"_added": b & ~a})
    data.update(old_S=before["S"], old_90_pass=before["S90"] & (before["F"] > .5),
                new_90_pass=data["S90"] & (data["F"] > .5))
    data["changed_request"] = np.broadcast_to((z!=old["z"])[:,None], live.shape[:2])
    data["same_exec"] = arr["live"][:,:,8] == old["live"][:,:,8]
    data["delta_sq"] = (data["S"]-before["S"])**2
    data["gain10"] = data["S"]-before["S"] >= .10-1.e-7
    data["drop10"] = before["S"]-data["S"] >= .10-1.e-7
    data["kept_90_pass"] = data["old_90_pass"] & data["new_90_pass"]
    # Define difficulty using only the opposite half of the A10 keys.
    split = before["S"].reshape(len(rows), 2, 3)[:, ::-1, :].mean(-1).repeat(3, axis=1)
    strata = dict(low=split < .70, mid=(split >= .70) & (split < .90), high=split >= .90)
    for name, m in strata.items():
        data[name+"_n"] = m
        data[name+"_S"] = data["S"] * m
        data[name+"_old_S"] = before["S"] * m
    extra = {}
    if "audit" in arr and "audit" in old:
        for name, block in (("old", old), ("post", arr)):
            f = eval32.fields(block["audit"], np.arange(8)[None, :, None])
            for metric in ("W90", "W", "S90"):
                extra[name+"_"+metric] = f[metric]
                extra[name+"_"+metric+"_distinct"] = f[metric].any(-1).sum(-1)
        extra["kept_W90"] = extra["old_W90"] & extra["post_W90"]
    result = []
    for log in np.unique(groups):
        idx = groups == log
        sums = lambda d: {k: np.sum(v[idx], axis=0, dtype=np.float64).tolist() for k, v in d.items()}
        result.append(dict(log=int(log), n=int(idx.sum()), live=sums(data), audit=sums(extra)))
    return result


def call(path, args, rows, forced):
    spec = SimpleNamespace(ckpt=path, panel=args.panel, forced=forced,
                           blocked_by=None, workers=args.workers)
    return eval32.run(spec, rows, None)[0]


def run(args):
    seed, arm, epoch, panel = args.seed, args.arm, args.epoch, args.panel
    if (arm == "A10") != (epoch == 0):
        raise ValueError("A10 is the shared baseline at epoch 0")
    root = base("private", seed, arm)
    if panel == "dev":
        old = scores(panel, "A", 10)
    else:
        cache = base("private", 901931, "A10")/"extra00.npz"
        if not cache.exists() and arm == "A10":
            rows = scores(panel, "D0", 0)["row"]
            save_array(cache, **call(checkpoint("A", 10), args, rows, False))
        with np.load(cache, allow_pickle=False) as f:
            old = {key: f[key] for key in f.files}
    if epoch:
        arr = call(root/f"epoch{epoch:02}.ckpt", args, old["row"], epoch == 5 and panel == "dev")
        save_array(root/f"{panel}{epoch:02}.npz", **arr)
    else:
        arr = old
    put(base("public", seed, arm)/f"{panel}{epoch:02}.json.gz",
        dict(arm=arm, seed=seed, epoch=epoch, panel=panel, live_keys=eval32.LIVE,
             audit_keys=eval32.AUDIT if "audit" in arr else (), counts=counts(arr, old)))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--arm", choices=("A10", *ARMS), required=True)
    p.add_argument("--epoch", type=int, choices=range(6), required=True)
    p.add_argument("--panel", choices=("dev","extra"), required=True)
    p.add_argument("--seed", type=int, default=901931)
    p.add_argument("--workers", type=int, default=4)
    run(p.parse_args())

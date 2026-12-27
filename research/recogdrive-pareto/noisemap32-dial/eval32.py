"""Single-device, post-checkpoint evaluation. Publish only counts.json from --out.

Use the R27 live-env.sh paths and feed32.sample_input. K=1 always uses a
separate single-trajectory call. --forced adds a disjoint 8 x 2 audit.
For the common first-choice exclusion use --blocked-by self at epoch 0
and --blocked-by /private/panel/epoch00 at all other epochs.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np

from dial_pair_credit import terms
from sim32 import init_cpu, score
from runtime32 import settings


LIVE = tuple(range(320101, 320107))
AUDIT = tuple(range(320201, 320217))
COLUMNS = ("S", "NC", "DAC", "progress", "TTC", "comfort", "direction", "F")


def panel_rows(panel):
    if panel == "dev":
        try:
            with np.load(Path(os.environ["NEW"]) / "pool/D0/scored.npz") as table:
                return table["row"][128:]
        except (KeyError, FileNotFoundError):
            with np.load(Path(os.environ["P1"])/"curves/20/D0-19/private.npz") as table:
                return table["row"][(table["turn"]==0)&(table["fold"]==2)]
    with np.load(Path(os.environ["P1"]) / "attribution/e50/frozen/panel-1.npz") as table:
        return table["ids"]


def design(name):
    return np.load(Path(os.environ["P1"]) / "design" / (name + ".npy"),
                   allow_pickle=False)


def reference_rows(folder, rows):
    with np.load(Path(folder) / "scores.npz") as archive:
        index = {int(i): j for j, i in enumerate(archive["row"])}
        slots = [index[int(i)] for i in rows]
        return {k: archive[k][slots] for k in ("z", "live", "audit") if k in archive}


def restore(ckpt):
    import torch
    import intent_model
    ck = torch.load(ckpt, map_location="cpu", weights_only=True)
    agent = intent_model.create("D0", "stage2")
    agent.load_state_dict({k.removeprefix("agent."): v for k, v in ck["state_dict"].items()})
    meta = dict(arm=str(ck["arm"]), epoch=int(ck["epoch"]), step=int(ck["step"]))
    return agent.cuda().eval(), meta


def solve(agent, x, row, key, request_id):
    """Batch size one, independent control of all five denoising draws."""
    import torch
    from intent_model import request
    from curve import inputs
    rng = np.random.default_rng(np.random.SeedSequence([key, int(row)]))
    eps = torch.as_tensor(rng.standard_normal((6, 1, 8, 3)),
                          dtype=torch.float32, device="cuda")
    draws = iter(eps[1:].unbind(0))
    z = torch.tensor([int(request_id)], dtype=torch.long, device="cuda")
    with request(z), patch.object(torch, "randn_like",
                                  side_effect=lambda *_a, **_k: next(draws).clone()):
        sample = agent.action_head.get_action(x["last_hidden_state"], inputs(x),
                                              init_actions=eps[0].clone()).pred_traj
    return sample[0].float().cpu().numpy()


def run(args, rows, ref):
    import torch
    import intent_model
    from feed32 import sample_input

    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    agent, meta = restore(args.ckpt)
    if meta["epoch"] == 0:
        meta["arm"] = "D0"
    meta.update(panel=args.panel, live_keys=LIVE, audit_keys=AUDIT if args.forced else (),
                common_exclusion=bool(args.blocked_by))
    if args.blocked_by == "self" and meta["epoch"] != 0:
        raise ValueError("self is reserved for the epoch 0 reference")
    n = len(rows)
    arr = dict(row=rows, pi=np.empty((n, 8)), z=np.empty(n, int),
               live=np.empty((n, len(LIVE), 9)))
    if args.forced:
        arr["audit"] = np.empty((n, 8, 2, 9))
    if args.blocked_by:
        arr.update(blocked=np.empty(n, int), alt_z=np.empty(n, int),
                   alt_live=np.empty_like(arr["live"]))
    # Spawn independent CPU simulator workers. Submit each scene at once.
    jobs = []
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context("spawn"),
                             initializer=init_cpu) as pool:
        with torch.inference_mode():
            for t, row in enumerate(rows):
                x = sample_input(int(row))
                pi = intent_model.route(agent, x).softmax(-1)[0].cpu().numpy()
                z = int(pi.argmax())
                arr["pi"][t], arr["z"][t] = pi, z
                plans = [solve(agent, x, row, k, z) for k in LIVE]
                if args.forced:
                    plans.extend(solve(agent, x, row, k, j // 2)
                                 for j, k in enumerate(AUDIT))
                changed = False
                if args.blocked_by:
                    block = z if ref is None else int(ref["z"][t])
                    alt = int(np.argmax(np.where(np.arange(8) == block, -np.inf, pi)))
                    arr["blocked"][t], arr["alt_z"][t] = block, alt
                    changed = alt != z
                    if changed:
                        plans.extend(solve(agent, x, row, k, alt) for k in LIVE)
                job = pool.submit(score, (int(row), np.stack(plans)))
                jobs.append((job, changed))
        for t, (job, changed) in enumerate(jobs):
            y = job.result()
            arr["live"][t] = y[:len(LIVE)]
            if args.forced:
                arr["audit"][t] = y[len(LIVE):len(LIVE)+len(AUDIT)].reshape(8, 2, 9)
            if args.blocked_by:
                arr["alt_live"][t] = y[-len(LIVE):] if changed else arr["live"][t]
    logical = n * (len(LIVE)*(1 + int(bool(args.blocked_by))) +
                   len(AUDIT)*int(args.forced))
    reused = len(LIVE)*sum(not changed for _, changed in jobs) if args.blocked_by else 0
    meta.update(logical_calls=logical, decoded=logical-reused, simulated=logical-reused,
                reused=reused)
    return arr, meta


def parallel_run(args, rows, ref):
    # Each process retains the original one-scene, one-trajectory call and keys.
    # Partitioning is only over existing panel rows; no extra requests are made.
    chunks = np.array_split(np.arange(len(rows)),min(args.processes,len(rows)))
    with ProcessPoolExecutor(max_workers=len(chunks),mp_context=mp.get_context("spawn")) as pool:
        jobs = [pool.submit(run,args,rows[idx],
                            None if ref is None else {k:v[idx] for k,v in ref.items()})
                for idx in chunks]
        results = [job.result() for job in jobs]
    arr = {key:np.concatenate([part[0][key] for part in results],axis=0)
           for key in results[0][0]}
    meta = dict(results[0][1])
    for key in ("logical_calls","decoded","simulated","reused"):
        meta[key] = sum(part[1][key] for part in results)
    meta["evaluation_processes_per_device"] = len(chunks)
    return arr,meta


def fields(y, request_id):
    s, f = y[..., 0], y[..., 7] == 1
    w = f & (y[..., 8] == request_id)
    return {name: y[..., j] for j, name in enumerate(COLUMNS)} | dict(
        W=w, W90=w & (s >= .90), WS=w*s, FS=f*s, low60=s < .60,
        zero=s == 0, S90=s >= .90)


def joint_sums(y, pi, z):
    """One scalar per scene; eligibility is applied via separate output strata."""
    out = {}
    ones = np.ones(len(y))
    row = np.arange(len(y))
    all_fields = fields(y, np.arange(8)[None, :, None])
    for key in ("W", "W90", "WS"):
        u = all_fields[key].astype(np.float64)
        cp, per, _ = terms(pi, u, ones, "pair")
        rp, repeat, _ = terms(pi, u, ones, "repeat")
        any2, _, _ = terms(pi, u, ones, "set_only")
        for name, a in (("C_pi", cp), ("C_g", per[row, z]), ("any2", any2),
                        ("repeat_pi", rp), ("repeat_g", repeat[row, z])):
            out[name + "_" + key] = a
    return out


def emit_counts(arr, meta, logs, support, ref=None):
    # Anonymous integer log indices are assigned on the full design before slicing.
    rows, pi, z = arr["row"], arr["pi"], arr["z"]
    groups = logs[rows]
    multi = support[rows].astype(bool).sum(1) >= 2
    masks = {"all": np.ones(len(rows), bool), "multi": multi, "single": ~multi}
    if "blocked" in arr:
        masks["witnessed_primary_and_backup"] = multi & support[rows, arr["blocked"]].astype(bool)
    partitions = []
    for log in np.unique(groups):
        base = groups == log
        for name, mask in masks.items():
            idx = np.flatnonzero(base & mask)
            partitions.append((dict(log=int(log), stratum=name, n_log=int(base.sum()),
                                    n=len(idx)), idx))
    output = []

    def put(stage, key, data):
        for hdr, idx in partitions:
            sums = {k: float(v[idx].sum(dtype=np.float64)) for k, v in data.items()}
            output.append(dict(**hdr, stage=stage, key=key, sums=sums))

    for name, req in (("live", "z"), ("alt_live", "alt_z")):
        if name not in arr:
            continue
        for j, key in enumerate(LIVE):
            y = arr[name][:, j]
            data = fields(y, arr[req])
            data.update({f"requested_{k}": arr[req] == k for k in range(8)})
            if name == "alt_live":
                allowed = y[..., 8] != arr["blocked"]
                data.update(changed=arr[req] != z, actually_allowed=allowed,
                            feasible_allowed=allowed & (y[..., 7] == 1))
            put(name, key, data)

    if "audit" in arr:
        audit = arr["audit"]
        put("joint", None, joint_sums(audit, pi, z))
        for j, key in enumerate(AUDIT):
            request, draw = divmod(j, 2)
            data = fields(audit[:, request, draw], request)
            if ref is not None and "audit" in ref:
                old = fields(ref["audit"][:, request, draw], request)
                for what in ("W", "W90", "S90"):
                    a, b = old[what], data[what]
                    for kind, v in (("old", a), ("kept", a & b),
                                    ("lost", a & ~b), ("added", ~a & b)):
                        data[what + "_" + kind] = v
            put("audit", key, data)
    return dict(**meta, counts=output)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ckpt", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--panel", required=True, choices=("dev", "extra"))
    p.add_argument("--forced", action="store_true")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--processes",type=int,default=int(settings().get("evaluation_processes_per_device",1)))
    p.add_argument("--blocked-by", help="epoch00 directory for this panel, or self at epoch 0")
    args = p.parse_args()
    os.umask(0o077)
    args.out.mkdir(parents=True, exist_ok=True)
    rows = panel_rows(args.panel)
    ref = (reference_rows(args.blocked_by, rows)
           if args.blocked_by and args.blocked_by != "self" else None)
    arr, meta = (parallel_run(args,rows,ref) if args.processes>1 else run(args,rows,ref))
    with (args.out / "scores.tmp").open("wb") as f:
        np.savez(f, **arr)
    (args.out / "scores.tmp").replace(args.out / "scores.npz")
    logs = np.unique(design("group"), return_inverse=True)[1].reshape(-1)
    data = emit_counts(arr, meta, logs, design("support"), ref)
    with (args.out / "counts.tmp").open("w") as f:
        json.dump(data, f, allow_nan=False, separators=(",", ":"))
        f.write("\n")
    (args.out / "counts.tmp").replace(args.out / "counts.json")


if __name__ == "__main__":
    main()

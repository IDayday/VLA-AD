"""Reissue actual NAVSIM forecasts for the fixed candidate/reference head ladder."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

from action import Action, CHOICES, HOME, ORIGINAL
sys.path.insert(0, str(ORIGINAL / "src/edge_target_explore"))
from navhard_a_search import inputs


BASE_ASSETS = ORIGINAL / "runtime/edge-target-explore/human-same-anchor-ab/numeric-assets.json"
PREDICTIONS = {
    ("TEST", "A"): ORIGINAL / "runtime/edge-target-explore/human-same-anchor-ab/initial/TEST/e10-a00.json",
    ("TEST", "B"): ORIGINAL / "runtime/edge-external/proposal-ensemble-exact-cpu/official/TEST/proposal-ensemble-se2-mean.json",
    ("NAVHARD", "B"): ORIGINAL / "runtime/edge-target-explore/ensemble-navhard-exact/proposal-ensemble-se2-mean.json",
}
COUNTS = {"TEST": 12146, "NAVHARD": 5912}


def signature(path):
    path = Path(path)
    with path.open("rb") as stream:
        sha = hashlib.file_digest(stream, "sha256").hexdigest()
    return {"path": str(path), "sha256": sha}


def write(path, data):
    path.parent.mkdir(exist_ok=True, parents=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.pending")
    temporary.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n")
    temporary.replace(path)


def request_list(split, synthetic):
    return tuple((role, k) for role in ("AB" if split == "TEST" else "B") for k in
                 (("p6-r3",) if synthetic else CHOICES))


def worker(split, assets, requests, rows):
    torch.set_num_threads(1)
    index, _, aux = inputs(split)
    actor = Action(assets)
    issued = np.empty((len(rows), len(requests), 8, 3), np.float32)
    for start in range(0, len(rows), 32):
        ids = rows[start:start+32]
        batch = index.gather(ids)
        histories = torch.from_numpy(np.asarray(aux[ids]).copy())
        for i in range(len(ids)):
            causal = (batch["z"][i:i+1], batch["query"][i:i+1], histories[i:i+1])
            issued[start+i] = torch.cat(actor.bank(*causal, requests)).numpy()
    return issued


def baseline_check(split, role, tokens, value):
    path = PREDICTIONS[split, role]
    saved = json.loads(path.read_bytes())
    reference = np.asarray([saved[t] for t in tokens], np.float32)
    np.testing.assert_array_equal(value.view(np.uint32), reference.view(np.uint32),
                                  err_msg=f"Unmodified {role} for {split} must match the formal run")
    return signature(path)


def prepare(mode, assets):
    for role in "AB":
        for k, (np_, nr) in CHOICES.items():
            if mode == "synthetic" and k != "p6-r3":
                continue
            name = f"c4-scale-{mode}-{role.lower()}-{k}"
            write(HOME / "inputs/policies" / f"{name}.json",
                  {"assets": signature(assets), "role": role, "variant": k,
                   "generators": list((271011, 271012, 271071, 271072, 271073, 271074)[:np_]),
                   "reference_indices": list(range(nr))})


def smoke():
    path = ORIGINAL / "delivery/edge-g2-94-92/example-features.npz"
    requests = request_list("TEST", False)
    actor = Action(signature(BASE_ASSETS))
    torch.set_num_threads(1)
    with np.load(path, allow_pickle=False) as file:
        z, q, aux = (torch.from_numpy(file[k]) for k in ("z", "query", "aux"))
        tokens = file["tokens"].astype(str)
        bank = np.stack([torch.cat(actor.bank(z[i:i+1],q[i:i+1],aux[i:i+1],requests)).numpy()
                         for i in range(len(tokens))])
    anchors = {role: baseline_check("TEST", role, tokens, bank[:, requests.index((role, "p6-r3"))])
               for role in "AB"}
    changes = {role+"-"+tag: int(np.any(bank[:, i] != bank[:, requests.index((role, "p6-r3"))], axis=(1,2)).sum())
               for i, (role, tag) in enumerate(requests)}
    write(HOME/"results/ablation-smoke.json", {"rows":len(tokens), "published_baseline":anchors,
                                               "changed_rows":changes, "assets":signature(BASE_ASSETS)})
    print(changes, flush=True)


def export(mode, split, assets_path, workers):
    assets = signature(assets_path)
    index, tokens, _ = inputs(split)
    if len(tokens) != COUNTS[split] or len(set(tokens)) != len(tokens):
        raise ValueError("Unexpected official observation manifest")
    order = np.argsort(index.coordinates[:, 0], kind="stable")
    requests = request_list(split, mode == "synthetic")
    run = partial(worker, split, assets, requests)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        merged = np.concatenate(list(pool.map(run, np.array_split(order, workers))))[np.argsort(order)]
    if not np.isfinite(merged).all():
        raise ValueError("Nonfinite forecast")
    output = HOME / "results" / mode / split
    forecasts, base = {}, {}
    for i, (role, tag) in enumerate(requests):
        if mode == "original" and tag == "p6-r3":
            base[role] = baseline_check(split, role, tokens, merged[:, i])
            continue
        key = role + "-" + tag
        path = output / (key+".json")
        write(path, dict(zip(tokens.tolist(), merged[:, i].tolist(), strict=True)))
        forecasts[key] = signature(path)
    write(output / "exports.json", {"forecasts": forecasts, "baseline": base, "assets": assets,
                                     "observations": len(tokens)})
    print(split, len(tokens), sorted(forecasts), flush=True)


def score(mode, protocol, workers):
    split = "NAVHARD" if protocol == "navhard" else "TEST"
    stored = HOME/"results"/mode/split
    roster = json.loads((stored/"exports.json").read_bytes())
    path = stored/"official"/protocol
    if (path/"complete.json").is_file():
        return
    path.parent.mkdir(exist_ok=True,parents=True)
    role = "A" if protocol == "v1" else "B"
    cmd = [sys.executable,"-Bu",str(HOME/"code/nav_official.py"),"--protocol",protocol,"--split",split,
           "--workers",str(workers),"--verify-scenes","4","--output",str(path)]
    for name, spec in roster["forecasts"].items():
        if name.startswith(role+"-"):
            if signature(spec["path"]) != spec:
                raise ValueError(f"Forecast signature changed for {name}")
            cmd += ["--predictions",f"{name}={spec['path']}"]
    subprocess.run(cmd,cwd=ORIGINAL,check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare","smoke","export","score"])
    parser.add_argument("argument", nargs="?")
    parser.add_argument("--assets", type=Path, default=BASE_ASSETS)
    parser.add_argument("--mode", choices=["original","synthetic"], default="original")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.action=="prepare":
        prepare(args.mode,args.assets)
    elif args.action=="smoke":
        smoke()
    elif args.action=="export":
        export(args.mode,args.argument,args.assets,args.workers)
    else:
        score(args.mode,args.argument,args.workers)

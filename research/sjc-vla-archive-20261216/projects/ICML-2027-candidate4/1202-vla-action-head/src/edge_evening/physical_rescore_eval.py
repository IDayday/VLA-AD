"""Choose a score head on B and evaluate matched score supervision on the same physical menu."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from physical_rescore import KINDS, SEEDS, ROOT, GEOMETRY, REG, labels, original, read, sha, store
from train import atomic_file

CONTROL = ("fixed-slot", "reencode")
MEANS = tuple(k + "-mean" for k in KINDS)
INDIVIDUAL = tuple(f"{k}-{s}" for k in KINDS for s in SEEDS)
ALL = CONTROL + MEANS + INDIVIDUAL

class Readout(torch.nn.Module):
    def __init__(self, names):
        super().__init__()
        proof = read(ROOT / "trained/complete.json")
        self.heads = torch.nn.ModuleDict()
        for kind in KINDS:
            for seed in SEEDS:
                key = f"{kind}-{seed}"
                if key not in names and kind + "-mean" not in names:
                    continue
                path = ROOT / "trained" / (key + ".pt")
                if sha(path) != proof["weights"][key]:
                    raise ValueError("Source-trained scorer changed")
                model = original().value
                model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
                self.heads[key] = model
        self.eval().requires_grad_(False)

    @torch.inference_mode()
    def forward(self, x, before, after, names):
        result = {"fixed-slot": before.mean(-1).argmax(1), "reencode": after.mean(-1).argmax(1)}
        for kind in KINDS:
            scores = []
            for seed in SEEDS:
                key = f"{kind}-{seed}"
                if key in self.heads:
                    p = self.heads[key](x).sigmoid()
                    scores.append(p)
                    if key in names:
                        result[key] = p.mean(-1).argmax(1)
            if kind + "-mean" in names:
                if len(scores) != len(SEEDS):
                    raise ValueError("Incomplete four-seed score average")
                result[kind + "-mean"] = torch.stack(scores).mean(0).mean(-1).argmax(1)
        return {k: result[k] for k in names}

def decisions(split, names):
    home = ROOT / "cohorts" / split
    binding = read(home / "complete.json")
    for filename, key in (("latent.npy","latent"), ("priors.npz","priors"), ("commands.npz","commands")):
        if sha(home / filename) != binding["files"][key]:
            raise ValueError("Recomputed physical menu or features changed")
    x = np.load(home / "latent.npy", mmap_mode="r")
    with np.load(home / "priors.npz") as d:
        before, after = d["before"], d["after"]
    with np.load(home / "commands.npz") as d:
        t = d["tokens"].astype(str)
    model = Readout(names)
    torch.set_num_threads(5)
    parts = {n: [] for n in names}
    for start in range(0, len(x), 80):
        i = slice(start, start + 80)
        choice = model(torch.from_numpy(np.array(x[i])), torch.from_numpy(before[i]), torch.from_numpy(after[i]), names)
        for k, v in choice.items():
            parts[k].append(v.numpy())
    return t, {n: np.concatenate(p) for n, p in parts.items()}

def nominate(values):
    primary = max((*CONTROL, *MEANS), key=lambda k: min(values[k]["v1"]-94, values[k]["v2"]-92))
    within = list(dict.fromkeys([primary, *CONTROL, *MEANS, *(f"new-native-mix-{s}" for s in SEEDS)]))
    f = ROOT / "frozen-policy.json"
    design = dict(status="FULL_DESIGN_FROZEN_FOR_CONFIRMATION", single_nomination=primary, transfer_nomination="new-native-mix-mean",
                  nominees={"fixed":"fixed-slot", "absolute":"old-native-mix-mean", "soft":"teacher-soft-mean",
                            "new":"new-native-mix-mean", "only":"new-native-only-mean"},
                  rows=3072, design=values, registered=sha(REG), source=sha(ROOT/"trained/complete.json"),
                  geometry=sha(GEOMETRY/"frozen-policy.json"), within_geometry=within, formal_arms=within+["six-components", "drivor-mean"])
    if f.exists() and read(f) != design:
        raise ValueError("Source-domain nomination changed")
    store(f, design)
    plugin = Path(__file__).with_name("physical_rescore_deploy.py")
    for name in within:
        target = ROOT / "policies" / name
        weight = target / "policy.json"
        store(weight, dict(name=name, frozen=sha(f)))
        store(target/"hug-entry.json", dict(kind="custom", method=name, weights=str(weight), weights_sha256=sha(weight), plugin=str(plugin),plugin_sha256=sha(plugin)))
    print(primary, {k:values[k] for k in (*CONTROL, *MEANS)}, flush=True)

def internal(split):
    names = ALL if split == "design" else read(ROOT/"frozen-policy.json")["within_geometry"]
    t, index = decisions(split, names)
    y = labels(split, False)
    if y.shape != (len(t),64,2):
        raise ValueError("Unexpected native label table")
    raw = {k: y[np.arange(len(t)), v].astype(float)*100 for k,v in index.items()}
    values = {k:dict(zip(("v1","v2"), a.mean(0).tolist(), strict=True)) for k,a in raw.items()}
    if split == "design":
        nominate(values)
        return
    from advantage import recordings
    rg, ix, count = np.unique(recordings(t),return_inverse=True,return_counts=True)
    boot = np.random.default_rng(271150).multinomial(len(rg), np.full(len(rg),1/len(rg)),size=10000)
    pairs = {}
    for a in names:
        for b in ("old-native-mix-mean","teacher-soft-mean","fixed-slot","reencode"):
            if a == b:
                continue
            delta = raw[a] - raw[b]
            total = np.stack([np.bincount(ix, weights=s) for s in delta.T],axis=1)
            bounds = np.quantile((boot@total)/(boot@count)[:,None],[.025,.975],axis=0).T
            pairs[f"{a} minus {b}"] = {p:dict(diff=float(m),ci95=ci.tolist()) for p,m,ci in zip(("v1","v2"),delta.mean(0),bounds,strict=True)}
    store(ROOT/"confirmation.json",dict(rows=len(t),recordings=len(rg),scores=values,comparisons=pairs,freeze=sha(ROOT/"frozen-policy.json")))

def export(split):
    f = read(ROOT/"frozen-policy.json")
    tokens, ids = decisions(split, f["within_geometry"])
    with np.load(ROOT/"cohorts"/split/"commands.npz") as d:
        new = d["poses"]
    from physical_eval import assets
    t, old, _, priors, _ = assets(split)
    if not np.array_equal(t, tokens):
        raise ValueError("Different inputs for original reference heads")
    r = np.arange(len(t))
    traj = {k:new[r,i] for k,i in ids.items()}
    traj.update({"six-components":old[r,priors.mean(-1).argmax(1)],"drivor-mean":old[:,64]})
    if list(traj)!=f["formal_arms"]:
        raise ValueError("Formal cohort differs from frozen policy")
    path = ROOT/"official"/split
    path.mkdir(parents=True, exist_ok=True)
    files, aliases = {}, {}
    for k,p in traj.items():
        if not np.isfinite(p).all() or p.shape != (len(t),8,3):
            raise ValueError("Invalid forecast")
        data = json.dumps(dict(zip(tokens.tolist(),p.tolist(),strict=True)),separators=(",",":"),allow_nan=False).encode()
        target = path/(k+".json")
        atomic_file(target, lambda h: h.write(data))
        files[k] = sha(target)
        aliases[k] = k
    store(path/"exports.json",dict(files=files, aliases=aliases, rows=len(tokens), bound=sha(ROOT/"frozen-policy.json")))

if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("internal","export","score","stats"))
    parser.add_argument("split",choices=("design","confirm","TEST","NAVHARD"))
    parser.add_argument("--protocol",choices=("v1","v2","navhard"))
    args=parser.parse_args()
    if args.action=="internal":internal(args.split)
    elif args.action=="export":export(args.split)
    else:
        import official
        official.ROOT=ROOT
        if args.action=="score":official.score(args.split,args.protocol)
        else:official.summarize(args.split)

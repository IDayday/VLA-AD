"""Evaluate a full-bank generator with a high-bank router. Trusted local archives only.

P1=... QROOT=... python -B swap_router.py --arm D0 --epoch 20 --out /new/D0hr.ckpt
Use D0hr:D0:/new/D0hr.ckpt in the original curve.py, with a fresh output directory.
The artifact has no optimizer, Lightning loop or resume metadata. Never train from it.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile

# noisemap20-high-d0-e20/verified.json and noisemap20-sft-controls/retained.json
PINS = {
    "D0": "9c7c8d49f643e5148d7ed806436700a3b425dabc99168ff04dbf8a4142bee388",
    "D10": "b11b7878a9b6a9df83360a6a6296beb174a42404cf7b12d8a4ae194a45478d3e",
    "high": "f59a01cd63e79a1b99f131c83a18eaf89532cbf6b570dc64d417d8c74d5f4258",
}
HEAD = "agent.action_head."
ROUTER = {HEAD + "route." + name: shape for name, shape in {
    "0.weight": (1560,), "0.bias": (1560,), "1.weight": (192, 1560),
    "1.bias": (192,), "3.weight": (8, 192), "3.bias": (8,),
}.items()}
INTENT = HEAD + "model.timestep_encoder.intent.weight"


def combine(base, high):
    """Return references only. Neither source state is mutated."""
    if base.keys() != high.keys() or tuple(base[INTENT].shape) != (9, 384):
        raise ValueError("Incompatible planner states")
    if {k for k in base if ".route." in k} != ROUTER.keys():
        raise ValueError("Unexpected router layout")
    for k, x in base.items():
        if x.shape != high[k].shape or x.dtype != high[k].dtype:
            raise ValueError("Shape or dtype mismatch at " + k)
        if k in ROUTER and tuple(x.shape) != ROUTER[k]:
            raise ValueError("Invalid router dimensions at " + k)
    return {k: high[k] if k in ROUTER else x for k, x in base.items()}


def digest(file):
    h = hashlib.sha256()
    with file.open("rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def archive(root, role, seed, epoch):
    # Require the published D0-19 anchor in each root, even for later epochs.
    folder = root / "sota"
    anchor = folder / "D0-19/epoch020-step13300-full.json"
    if json.loads(anchor.read_bytes())["sha256"] != PINS["high" if role == "high" else "D0"]:
        raise ValueError("Wrong P1/QROOT archive lineage")
    run = ("D0" if role == "high" else role) + "-" + str(seed)
    step = epoch * 665
    stem = folder / run / f"epoch{epoch:03d}-step{step}"
    side = Path(str(stem) + "-full.json")
    if not side.exists():
        side = Path(str(stem) + "-weights.json")
    record = json.loads(side.read_bytes())
    file = side.with_suffix(".ckpt")
    if (record["file"], record["epoch"], record["step"], record["bytes"]) != (
            file.name, epoch, step, file.stat().st_size):
        raise ValueError("Archive metadata mismatch")
    sha = digest(file)
    if sha != record["sha256"] or ((epoch, seed) == (20, 19) and sha != PINS[role]):
        raise ValueError("Checkpoint digest mismatch")
    return file, sha


def publish(base, high, out, metadata):
    import torch
    state = combine(base, high)
    with tempfile.TemporaryDirectory(dir=out.parent) as d:
        temp = Path(d) / "eval.ckpt"
        torch.save(dict(state_dict=state, evaluation_only=True, source=metadata), temp)
        restored = torch.load(temp, map_location="cpu", weights_only=True)["state_dict"]
        if restored.keys() != base.keys():
            raise ValueError("Export lost keys")
        for k, v in restored.items():
            ref = high[k] if k in ROUTER else base[k]
            if (v.shape != ref.shape or v.dtype != ref.dtype or
                    not torch.equal(v.contiguous().reshape(-1).view(torch.uint8),
                                    ref.contiguous().reshape(-1).view(torch.uint8))):
                raise ValueError("Export changed bytes at " + k)
        temp.chmod(0o400)
        os.link(temp, out)  # Atomic, no replacement even on a concurrent run.


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arm", choices=["D0", "D10"], required=True)
    p.add_argument("--epoch", type=int, required=True)
    p.add_argument("--seed", type=int, default=19, choices=[19, 37, 71])
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if a.epoch < 1 or not a.out.parent.is_dir() or os.path.lexists(a.out):
        p.error("Use a positive epoch and an unused output path in an existing directory")
    import torch
    records = [archive(Path(os.environ[key]), role, a.seed, a.epoch)
               for key, role in [("P1", a.arm), ("QROOT", "high")]]
    if records[0][1] == records[1][1]:
        raise ValueError("Identical source archives")
    states = []
    for file, _ in records:
        obj = torch.load(file, map_location="cpu", weights_only=False)
        if (obj["epoch"], obj["global_step"], len(obj["state_dict"])) != (
                a.epoch - 1, a.epoch * 665, 562):
            raise ValueError("Expected matching Stage 2 checkpoints")
        states.append(obj["state_dict"])
        del obj
    meta = dict(arm=a.arm, seed=a.seed, epoch=a.epoch, full_sha256=records[0][1],
                high_D0_sha256=records[1][1], keys=sorted(ROUTER))
    publish(*states, a.out, meta)
    print(json.dumps(dict(source=meta, evaluation_sha256=digest(a.out))))


if __name__ == "__main__":
    main()

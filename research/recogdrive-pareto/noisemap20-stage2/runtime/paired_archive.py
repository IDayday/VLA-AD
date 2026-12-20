"""Pair interleaved ten-epoch evaluations using the checkpoint actually scheduled by evaluate_retained.py."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile
import numpy as np
import torch
from comparison import compare, p, qroot, sha
from retention import rows


def read(f):
    return json.loads(f.read_bytes())


def snapshot(root, epoch):
    d = root / "sota/D0-19"
    assert epoch in read(d / "index.json")["scored"]
    candidates = sorted(d.glob(f"epoch{epoch:03d}-step*-*.json"))
    assert len(candidates) == 1
    meta = read(candidates[0])
    f = d / meta["file"]
    assert f == candidates[0].with_suffix(".ckpt")
    assert f.stat().st_size == meta["bytes"] and sha(f) == meta["sha256"]
    assert meta["step"] == 665 * epoch and meta["epoch"] == epoch

    def load(path):
        rec = torch.load(path, map_location="cpu", weights_only=False)
        assert rec["epoch"] + 1 == epoch and rec["global_step"] == 665 * epoch
        return rec["state_dict"]

    weights = load(f)
    assert len(weights) == 562
    original = root / "formal/D0-19" / f"epoch{epoch}.ckpt"
    frozen = None
    if original.exists():
        try:
            original_weights = load(original)
            frozen = sha(original)
        except FileNotFoundError:
            frozen = None
        if frozen is not None:
            assert weights.keys() == original_weights.keys()
            assert all(torch.equal(v, original_weights[k]) for k, v in weights.items())
    digest = hashlib.sha256()
    for k in sorted(weights):
        digest.update(k.encode() + b"\0")
        digest.update(
            weights[k].contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()
        )
    return dict(
        epoch=epoch,
        step=665 * epoch,
        full=meta["full"],
        archive=meta["sha256"],
        frozen=frozen,
        tensors=len(weights),
        state=digest.hexdigest(),
        evaluation="retained",
        transient_compared=frozen is not None,
    )


def collect(e, folder):
    assert 100 < e < 200 and e % 10 == 0 and e != 150
    torch.set_num_threads(1)
    out = folder / str(e)
    out.mkdir(exist_ok=True, parents=True)
    if (out / "verified.json").exists():
        print(e, "paired previously")
        return
    curves = [a / f"curves/{e}/D0-19" for a in (p, qroot)]
    results = {}
    proof = {}
    training = {}
    for name, base, d in zip(["full", "high"], [p, qroot], curves):
        proof[name] = snapshot(base, e)
        f = base / "formal/D0-19"
        cfg = read(f / "config.json")
        history = []
        with (f / "progress.jsonl").open("r") as stream:
            for line in stream:
                x = json.loads(line)
                if x["epoch"] > e:
                    break
                if x["phase"] != "train" or x["epoch"] == e:
                    history.append(x)
        assert (
            history[-1]["epoch"] == e
            and history[-1]["step"] == 665 * e
            and history[-1]["phase"] == "epoch"
        )
        training[name] = dict(
            config=cfg,
            weights=proof[name]["archive"],
            history=history,
            source="retained",
        )
        results[name + "-report"] = read(d / "report.json")
    assert proof["full"]["state"] != proof["high"]["state"]
    for k in (
        "seed",
        "arm",
        "scale",
        "trunk",
        "train",
        "val",
        "precision",
        "steps",
        "epochs",
        "probe",
        "initialization",
    ):
        assert training["full"]["config"][k] == training["high"]["config"][k]
    results.update(train=training, table=read(qroot / "table/manifest.json"))
    results["summary"] = {
        k: compare(*curves, j) for j, k in enumerate(("natural", "turn"))
    }
    a, b = [dict(np.load(d / "private.npz")) for d in curves]
    for k in ("row", "fold", "turn"):
        np.testing.assert_array_equal(a[k], b[k])
    results["retention"] = {k: rows(a, b, j) for j, k in enumerate(("natural", "turn"))}
    results["verified"] = proof
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        for stem, data in results.items():
            dst = out / (stem + ".json")
            if dst.exists():
                assert read(dst) == json.loads(json.dumps(data, allow_nan=False))
                continue
            src = Path(tmp) / dst.name
            src.write_text(
                json.dumps(data, allow_nan=False, separators=(",", ":")) + "\n"
            )
            os.link(src, dst)
    print(
        e,
        "paired using retained checkpoints",
        {k: v["transient_compared"] for k, v in proof.items()},
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("epoch", type=int)
    cli.add_argument("target", type=Path)
    args = cli.parse_args()
    collect(args.epoch, args.target)

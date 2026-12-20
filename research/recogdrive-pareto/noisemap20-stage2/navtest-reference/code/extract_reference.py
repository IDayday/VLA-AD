"""Audit the on-disk public reference, extract only current model tensors for V1 S0."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import torch

EXPECTED = {
    "IL": "4569221da6962d4e26d21a463cd70c06a7ad4d76654943fb3870086f43bdb443",
    "RL": "23fb949b10387efeff87e093703d5faf41b61b9e5ead16d4076661e3c7c08a20",
}


def sha(f):
    with f.open("rb") as src:
        h = hashlib.sha256()
        for data in iter(lambda: src.read(2**22), b""):
            h.update(data)
        return h.hexdigest()


def load(role):
    ck = Path(os.environ[role + "_CKPT"])
    assert sha(ck) == EXPECTED[role]
    d = torch.load(ck, map_location="cpu", weights_only=False)
    sd = d["state_dict"]
    assert all(
        k.startswith("agent.action_head.") and isinstance(v, torch.Tensor)
        for k, v in sd.items()
    )
    return sd, dict(
        fingerprint=EXPECTED[role],
        bytes=ck.stat().st_size,
        step=d.get("global_step"),
        epoch=d.get("epoch"),
        keys=len(sd),
    )


def extract(root):
    torch.set_num_threads(1)
    root.mkdir(exist_ok=True, parents=True)
    full, r = load("RL")
    il, desc_il = load("IL")
    prefix = "agent.action_head.old_policy."
    old = {
        "agent.action_head." + k.removeprefix(prefix): x
        for k, x in full.items()
        if k.startswith(prefix)
    }
    new = {k: x for k, x in full.items() if not k.startswith(prefix)}
    assert set(new) == set(il) == set(old) and len(new) == 347
    assert all(new[k].shape == il[k].shape == old[k].shape for k in new)
    result = dict(
        IL=desc_il,
        RL=r,
        old_not_IL=sum(not torch.equal(old[k], il[k]) for k in new),
        actor_not_IL=sum(not torch.equal(new[k], il[k]) for k in new),
        extracted=len(new),
    )
    print(result, flush=True)
    assert result["actor_not_IL"] > 0
    for name, state in (("released", new), ("publishedIL", il)):
        f = root / (name + ".pt")
        if not f.exists():
            buf = f.with_suffix(".part")
            torch.save(dict(state_dict=state), buf)
            buf.replace(f)
        data = torch.load(f, map_location="cpu", weights_only=True)["state_dict"]
        assert data.keys() == il.keys() and all(
            torch.equal(state[k], data[k]) for k in new
        )
        result[name] = sha(f)
    print("checked", result["extracted"])
    (root / "reference.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    extract(p.parse_args().root)

"""Separate retrained selector evaluation. No refitted requests enter the factorial table."""

import argparse
import json
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import torch
import extract
import fit_heads
import fit_value
from choice import METHODS
from curve import read, rng
from deploy_g import policy, read_panel
from deploy_h import observed
from generator_table import sha
from solo import solve, load_readouts

ARMS = ("G0", "G2")
SELECT = ("FullFP", "H3")


def folder(h, arm):
    assert arm in ARMS
    return h / "g19/refit" / arm


def extract_rows(h, arm, rank, world, probe):
    assert world == 16 and rank in range(world)
    src = folder(h, arm) if not probe else h / "g19/refit-probe" / arm
    epoch = 60 if not probe else 50
    train = SimpleNamespace(
        out=src, model=arm, epoch=epoch, rank=rank, world=world, test=probe
    )

    def ck(x, e):
        assert (x, e) == (arm, epoch)
        return policy(h, "G50" if probe else x, e)

    with patch.object(extract, "checkpoint", side_effect=ck):
        extract.generate(train)
    for kind in ("train", "held"):
        name = f"{kind}-{rank}.npz"
        with (
            np.load(src / name) as u,
            np.load(extract.P1 / "route-value/50/full" / name) as ref,
        ):
            n = len(u["row"])
            assert n == len(ref["row"]) or probe
            np.testing.assert_array_equal(u["row"], ref["row"][:n])
            np.testing.assert_array_equal(u["keys"], ref["keys"])
            for k in ("x", "pi"):
                np.testing.assert_allclose(u[k], ref[k][:n], atol=1e-6, rtol=0)
            if probe and kind == "train":
                np.testing.assert_allclose(
                    u["plans"], ref["plans"][:n], atol=2e-4, rtol=0
                )
    print("rows verified", arm, rank, world, flush=True)


def fit(h, arm):
    d = folder(h, arm)
    ck = h / "g19/train" / arm / "epoch60.ckpt"
    gen = sha(ck)
    assert gen == json.loads(ck.with_suffix(".json").read_bytes())["sha"]
    oldsrc = extract.P1 / "route-value/50/full"
    old = json.loads((oldsrc / "fit.json").read_bytes())
    for kind in ("train", "held"):
        i, x, sig = fit_value.get(d, kind)
        assert sig == gen
        ix, xx, _ = fit_value.get(oldsrc, kind)
        np.testing.assert_array_equal(i, ix)
        torch.testing.assert_close(x, xx, atol=1e-6, rtol=0)
    if not (d / "fit.json").exists():
        fit_value.run(d)
    current = json.loads((d / "fit.json").read_bytes())
    for k in ("training_hash", "validation_hash", "split", "logs"):
        assert current[k] == old[k]
    assert current["generator"] == gen
    proof = d / "refit-proof.json"
    doc = dict(
        arm=arm,
        epoch=60,
        full=dict(frozen=gen),
        starting_generator=old["generator"],
        labels=sha(d / "labels.npz"),
        inputs_equal=True,
        training_hash=current["training_hash"],
        validation_hash=current["validation_hash"],
        leaders=SELECT,
        training_replays=8192 * 25,
        supervised_rollouts=8192 * 24,
    )
    if proof.exists():
        assert json.loads(proof.read_bytes()) == doc
    else:
        proof.write_text(json.dumps(doc, indent=2) + "\n")
    if not (d / "heads/fit.json").exists():
        fit_heads.train(d, d / "heads", proof)
    assert json.loads((d / "heads/fit.json").read_bytes())["generator"] == gen
    print(arm, gen, "refitted", flush=True)


@torch.inference_mode()
def direct(h, arm, rank, world, probe):
    extract.device()
    torch.set_num_threads(1)
    gen, stamp = policy(h, arm, 50 if probe else 60)
    out = h / "g19/refit-probe" / arm if probe else folder(h, arm)
    src = extract.P1 / "route-value/50/full" if probe else out
    heads = h / "heads" if probe else out / "heads"
    meta = json.loads((heads / "fit.json").read_bytes())
    expected = meta["generator"]
    if probe:
        assert arm == "G50" and expected == sha(
            extract.P1 / "formal/D0-19/epoch50.ckpt"
        )
    else:
        assert expected == stamp
    assert meta["routes"] == sha(heads / "routes.npz")
    members = [load_readouts(path, expected) for path in [src, heads]]
    tokens = np.load(Path(os.environ["NAV8"]) / "tokens.npy")
    out.mkdir(exist_ok=True, parents=True)
    with np.load(heads / "routes.npz") as cache:
        for j in (0, 1):
            a = read_panel(h, j)
            ix = np.arange(rank, 16 if probe else len(a["ids"]), world)
            path = out / f"test-{j}-{rank}.npz"
            if path.exists():
                with np.load(path) as u:
                    assert (
                        u["code"] == sha(__file__)
                        and u["weights"] == stamp
                        and u["heads"] == meta["routes"]
                        and u["world"] == world
                    )
                    np.testing.assert_array_equal(u["ids"], a["ids"][ix])
                continue
            responses = []
            requests = []
            for i in ix:
                row = a["ids"][i]
                t = str(tokens[row])
                x = read(row, t)
                q, _, _, _ = observed(gen, x, members, meta["threshold"]["cutoff"])
                assert q[0] == a["route"][i, 0]
                if j == 0:
                    k = np.searchsorted(cache["ids"], row)
                    assert cache["ids"][k] == row
                    assert q[2:] == [cache[tag][k] for tag in METHODS]
                z = [q[1], q[2 + METHODS.index("H3")]]
                if probe:
                    np.testing.assert_array_equal(z, a["route"][i, 1:])
                requests.append(z)
                responses.append(
                    [
                        [
                            solve(
                                gen,
                                x,
                                torch.as_tensor(
                                    rng(t, key, "value-eval").standard_normal(
                                        (6, 1, 8, 3)
                                    ),
                                    dtype=torch.float32,
                                    device="cuda",
                                ),
                                label,
                            )
                            for key in a["keys"]
                        ]
                        for label in z
                    ]
                )
            assert np.isfinite(responses).all()
            if probe:
                with np.load(h / f"outcomes-{j}.npz") as ref:
                    cols = [ref["names"].tolist().index(k) for k in SELECT]
                    np.testing.assert_allclose(
                        ref["p"][ix][:, cols], responses, atol=2e-4, rtol=0
                    )
            extract.write(
                path,
                ids=a["ids"][ix],
                ix=ix,
                world=world,
                weights=stamp,
                heads=meta["routes"],
                code=sha(__file__),
                z=requests,
                p=responses,
            )
            print(arm, j, rank, len(ix), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("arm", choices=["G50", *ARMS])
    p.add_argument("action", choices=["rows", "fit", "direct"])
    p.add_argument("--rank", type=int, default=0)
    p.add_argument("--world", type=int, default=16)
    p.add_argument("--probe", action="store_true")
    a = p.parse_args()
    assert a.probe == (a.arm == "G50")
    if a.action == "fit":
        assert not a.probe
        fit(a.root, a.arm)
    else:
        (extract_rows if a.action == "rows" else direct)(
            a.root, a.arm, a.rank, a.world, a.probe
        )

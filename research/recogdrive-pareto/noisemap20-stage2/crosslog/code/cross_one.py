"""Fixed SFT choices, shared stimulation and single batch-size-one trajectories."""

import argparse
import json
import time
import os
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
from subset import subset, NAV, stamp
from deploy_g import policy, common
from extract import write, device
from intent_model import create, request
from export_bridge import checkpoint, file_sha
from boundary import replay_original
import curve

KEYS = [473401, 473407]
MODELS = ("G50", "G0", "G1", "G2", "B", "IL")


def load(name):
    if name.startswith("G"):
        return policy(Path(os.environ["OUT_NEW"]), name, 50 if name == "G50" else 60)
    a = create("B", "il" if name == "IL" else "stage2")
    if name == "B":
        f, digest = checkpoint("B", 50)
        state = torch.load(f, map_location="cpu", weights_only=False)["state_dict"]
        a.load_state_dict(
            {k.removeprefix("agent."): v for k, v in state.items()}, strict=True
        )
    else:
        digest = file_sha(Path(os.environ["IL_CKPT"]))
    return a.cuda().eval(), digest


def raw(model, x, t):
    ans = []
    for key in KEYS:
        p = torch.as_tensor(
            curve.rng(t, key, "value-eval").standard_normal((6, 1, 8, 3)),
            device="cuda",
            dtype=torch.float32,
        )
        u = iter(p[1:].unbind(0))
        with (
            request(None),
            patch.object(
                torch, "randn_like", side_effect=lambda _: next(u).clone()
            ) as call,
        ):
            y = model.action_head.get_action(
                x["last_hidden_state"], curve.inputs(x), init_actions=p[0].clone()
            ).pred_traj
        assert call.call_count == 5 and y.shape == (1, 8, 3)
        ans.append(y[0].cpu().numpy())
    return np.stack(ans)[None]


def ensure(root):
    f = root / "pre-50.npz"
    meta = json.loads(f.with_suffix(".json").read_bytes())
    assert file_sha(f) == meta["file"]
    with np.load(f) as r:
        ids = r["ids"]
        pi = r["x"][:, -8:]
        z = r["z"]
        assert r["names"].tolist() == ["D0", "FullFP", "H3"]
        np.testing.assert_array_equal(ids, subset())
        np.testing.assert_array_equal(pi.argmax(-1), z[:, 0])
    return ids, pi, z


@torch.inference_mode()
def gen(root, name, world, rank):
    torch.set_num_threads(1)
    device()
    ids, pi, z = ensure(root)
    p = root / "p1" / name
    p.mkdir(exist_ok=True, parents=True)
    tokens = np.load(NAV / "tokens.npy")
    dest = p / f"rows-{rank}.npz"
    idx = np.arange(rank, len(ids), world)
    if dest.exists():
        with np.load(dest) as r:
            np.testing.assert_array_equal(r["ids"], ids[idx])
            assert r["code"].item() == file_sha(Path(__file__))
        return
    begin = time.monotonic()
    a, h = load(name)
    controls = []
    solo = []
    for j in idx:
        token = str(tokens[ids[j]])
        x = curve.read(ids[j], token)
        if name.startswith("G"):
            c, d = common(a, x, token, pi[j], KEYS, z[j], not controls)
            controls.append(c)
        else:
            d = raw(a, x, token)
        solo.append(d)
        if len(solo) % 32 == 0:
            print(name, rank, len(solo), round(time.monotonic() - begin, 1), flush=True)
    assert np.isfinite(solo).all() and np.isfinite(controls).all()
    write(
        dest,
        ids=ids[idx],
        index=idx,
        y=controls,
        d=solo,
        z=z[idx],
        world=world,
        sha=h,
        code=file_sha(Path(__file__)),
        seconds=time.monotonic() - begin,
    )
    print("done", name, rank, len(idx))


def score(root, name, world, workers):
    ids, pi, z = ensure(root)
    p = root / "p1" / name
    r = []
    for i in range(world):
        with np.load(p / f"rows-{i}.npz") as a:
            assert (
                a["code"].item() == file_sha(Path(__file__))
                and a["world"].item() == world
            )
            r.append({k: a[k] for k in a.files})

    def combine(k):
        return np.concatenate([v[k] for v in r])

    order = np.argsort(combine("index"))
    np.testing.assert_array_equal(combine("index")[order], np.arange(len(ids)))
    np.testing.assert_array_equal(combine("ids")[order], ids)
    np.testing.assert_array_equal(combine("z")[order], z)
    assert len(set(x["sha"].item() for x in r)) == 1
    d = combine("d")[order]
    cond = name.startswith("G")
    plans = d.reshape(len(ids), -1, 8, 3)
    if cond:
        control = combine("y")[order]
        assert control.shape == (304, 145, 8, 3)
        plans = np.concatenate([control, plans], 1)
    assert plans.shape == (304, 151 if cond else 2, 8, 3)
    t0 = time.monotonic()
    a, _ = replay_original(ids, plans, workers)
    assert np.isfinite(a).all()
    np.testing.assert_array_equal(
        a[..., 7], (a[..., [1, 2, 4, 5, 6]] >= 0.999999).all(-1)
    )
    write(p / "out.npz", ids=ids, z=z, a=a)
    info = dict(
        name=name,
        frames=len(ids),
        input=stamp(ids),
        world=world,
        sha=r[0]["sha"].item(),
        code=file_sha(Path(__file__)),
        result=file_sha(p / "out.npz"),
        single=plans.shape[0] * (6 if cond else 2),
        all=plans.shape[0] * plans.shape[1],
        seconds=sum(float(v["seconds"]) for v in r),
        score_seconds=time.monotonic() - t0,
        keys=KEYS,
    )
    (p / "cost.json").write_text(json.dumps(info, indent=2) + "\n")
    print("scored", name, info["all"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("name", choices=MODELS)
    parser.add_argument("world", type=int)
    parser.add_argument("--rank", type=int)
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
    if args.rank is None:
        score(args.root, args.name, args.world, args.workers)
    else:
        gen(args.root, args.name, args.world, args.rank)

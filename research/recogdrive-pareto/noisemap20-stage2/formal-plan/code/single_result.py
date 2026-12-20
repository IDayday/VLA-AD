"""Paired one-request deployment evaluation. No scorer feedback or future labels during generation."""

import os
import argparse
import json
import time
import multiprocessing as mp
from pathlib import Path
from unittest.mock import patch
import numpy as np
from test_panel import design, KEYS as SECOND
from one import KEYS as FIRST
from export_bridge import file_sha
from samplers import source
from contrasts import intervals


NAMES = ("A", "B", "D0", "FullR", "Refresh")


def request_source(name):
    assert name in NAMES
    return "FullR" if name == "Refresh" else name


def config(root, name):
    directory = root / "train" / request_source(name)
    cfg = json.loads((directory / "config.json").read_bytes())
    assert cfg["arm"] == request_source(name)
    assert cfg["base"] == ("D0" if cfg["arm"] == "FullR" else cfg["arm"])
    assert (cfg["epoch"], cfg["mode"]) in (
        (50, "parity"),
        (100, "dry"),
        (200, "formal"),
    )
    assert cfg["global_batch"] == 64 and cfg["group"] == 16
    return directory, cfg


def resolve(root, name, step):
    directory, cfg = config(root, name)
    if step == 0:
        assert name != "Refresh"
        start, sha = source(cfg["base"], cfg["epoch"])
        assert sha == cfg["start"]
        return start, sha
    assert 0 < step <= cfg["steps"]
    if name == "Refresh":
        assert step in ((1202, 3606) if cfg["mode"] == "formal" else (16,))
    file = directory / f"step{step}.ckpt"
    sha = file_sha(file)
    assert (
        json.loads((directory / f"metrics{step:04}.json").read_bytes())["weights"]
        == sha
    )
    return file, sha


def heads(root, name, step, sha):
    if name not in ("FullR", "Refresh"):
        return None, "native"
    from formal_data import order, selector
    from solo import load_readouts

    _, cfg = config(root, name)
    if name == "FullR":
        folder = Path(os.environ["P1"]) / "route-value" / str(cfg["epoch"]) / "full"
        members, info = selector(folder, cfg["epoch"], order()[1])
        assert info == cfg["selector"]
    else:
        folder = root / "refresh" / str(step)
        meta = json.loads((folder / "fit.json").read_bytes())
        assert meta["generator"] == sha and meta["split"] == [6546, 1646, 512]
        assert meta["logs"] == [81, 20, 25]
        members = load_readouts(folder, sha)
    return members, file_sha(folder / "fit.json")


def select(agent, x, members):
    from intent_grpo import choose
    import torch

    if members is None:
        return choose(agent, x)
    from solo import decide

    native, z, _ = decide(agent, x, members, False)
    assert int(choose(agent, x).item()) == native
    return torch.tensor([z], device="cuda", dtype=torch.long)


def panels():
    base = Path(os.environ["P1"])
    with np.load(base / "value-study" / "50" / "fresh" / "fresh.npz") as old:
        part = old["parts"]
        primary = part[(part[:, 1] == 2) & (part[:, 2] == 0), 0]
    supplemental = design()[0]
    assert len(primary) == 256 and len(supplemental) == 992
    all_ids = np.r_[primary, supplemental]
    g = np.load(base / "design/group.npy")
    split = np.load(base / "design/split.npy")
    assert (split[all_ids] == 1).all() and len(set(g[all_ids])) == 44
    assert not set(g[all_ids]) & set(g[split == 0])
    return [(primary, FIRST), (supplemental, SECOND)]


def produce(root, arm, step):
    import torch
    import curve
    from intent_model import create, request
    from sharing import sample
    from train_pairs import enable
    from contextlib import nullcontext

    ck, sha = resolve(root, arm, step)
    members, selector_id = heads(root, arm, step, sha)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    a = create(arm if arm in ("A", "B") else "D0", "stage2")
    state = torch.load(ck, map_location="cpu", weights_only=False)["state_dict"]
    a.load_state_dict(
        {k.removeprefix("agent."): v for k, v in state.items()}, strict=True
    )
    del state
    a.cuda().eval()
    h = a.action_head
    h._init_stage3_runtime(h.config.grpo_cfg)
    assert h.eval_randn_clip_value == 1 and h.eval_min_sampling_denoising_std == 0.0001
    ts = np.load(Path(os.environ["NAV8"]) / "tokens.npy")
    t = time.monotonic()
    for fold, (ids, keys) in enumerate(panels()):
        dest = root / "eval" / f"{arm}-{step}-{fold}.npz"
        dest.parent.mkdir(exist_ok=True)
        if dest.exists():
            with np.load(dest) as f:
                assert (
                    f["sha"] == sha
                    and f["code"] == file_sha(Path(__file__))
                    and f["selector"] == selector_id
                )
            continue
        points, zs, checks, probes = [], [], [], []
        with torch.no_grad(), enable(h) as g:
            for start in range(0, len(ids), 16):
                ix = ids[start : start + 16]
                tokens = [str(ts[i]) for i in ix]
                parts = [curve.read(int(i), tkn) for i, tkn in zip(ix, tokens)]
                x = {k: torch.cat([p[k] for p in parts]) for k in parts[0]}
                # Route each observation separately to avoid reductions across adjacent frames.
                z = (
                    None
                    if arm in ("A", "B")
                    else torch.cat([select(a, w, members) for w in parts])
                )
                eps = torch.as_tensor(
                    np.array(
                        [
                            [
                                curve.rng(token, key, "value-eval").standard_normal(
                                    (6, 8, 3)
                                )
                                for key in keys
                            ]
                            for token in tokens
                        ]
                    ),
                    device="cuda",
                    dtype=torch.float32,
                )
                chain, plans = sample(h, x, z, eps, deploy=True)
                points.append(plans.cpu().numpy())
                zs.append(z.cpu().numpy() if z is not None else np.full(len(ix), -1))
                if start % 128 == 0:
                    probes.append((int(ix[0]), int(zs[-1][0]), eps[0, 0], plans[0, 0]))
            assert g.used == len(points) * 5
        with torch.no_grad():
            for i, lab, noise, p in probes:
                x = curve.read(i, str(ts[i]))
                u = iter(noise[1:].unbind(0))
                with (
                    request(torch.tensor([lab], device="cuda"))
                    if lab >= 0
                    else nullcontext(),
                    patch.object(
                        torch,
                        "randn_like",
                        side_effect=lambda v: next(u).unsqueeze(0).clone(),
                    ) as rng,
                ):
                    ref = h.get_action(
                        x["last_hidden_state"],
                        curve.inputs(x),
                        init_actions=noise[:1].clone(),
                    ).pred_traj
                assert rng.call_count == 5
                checks.append(float((p - ref[0]).abs().max()))
            assert max(checks) < 0.002, checks
        q = np.concatenate(points)
        assert q.shape == (len(ids), len(keys), 8, 3) and np.isfinite(q).all()
        with dest.with_suffix(".tmp").open("wb") as fo:
            np.savez(
                fo,
                ids=ids,
                z=np.concatenate(zs),
                plans=q,
                step=step,
                name=arm,
                sha=sha,
                keys=keys,
                checks=checks,
                code=file_sha(Path(__file__)),
                selector=selector_id,
            )
        dest.with_suffix(".tmp").replace(dest)
        print(
            arm,
            step,
            fold,
            len(ids),
            round(time.monotonic() - t, 2),
            max(checks),
            flush=True,
        )


def results(root, specs, workers):
    from label import execute, replay

    for fold, (ids, keys) in enumerate(panels()):
        g = np.load(Path(os.environ["P1"]) / "design/group.npy")[ids]
        ci, _ = intervals(g)
        values = []
        for spec in specs:
            file = root / "eval" / f"{spec}-{fold}.npz"
            q = np.load(file)
            np.testing.assert_array_equal(q["ids"], ids)
            np.testing.assert_array_equal(q["keys"], keys)
            assert (
                q["code"] == file_sha(Path(__file__))
                and f"{q['name']}-{q['step']}" == spec
            )
            model, step = spec.split("-")
            _, sha = resolve(root, model, int(step))
            assert str(q["sha"]) == sha
            if model in ("FullR", "Refresh"):
                _, cfg = config(root, model)
                head_dir = (
                    root / "refresh" / step
                    if model == "Refresh"
                    else Path(os.environ["P1"])
                    / "route-value"
                    / str(cfg["epoch"])
                    / "full"
                )
                assert str(q["selector"]) == file_sha(head_dir / "fit.json")
            else:
                assert str(q["selector"]) == "native"
            out = root / "eval" / f"{spec}-{fold}-metrics.npz"
            if out.exists():
                with np.load(out) as f:
                    assert str(f["source"]) == file_sha(file)
                continue
            values.append((spec, q["plans"], q["z"], file, out))
        if values:
            jobs = np.concatenate([q[1] for q in values], 1)
            with mp.get_context("fork").Pool(workers, initializer=replay.init) as pool:
                replayed = np.stack(pool.map(execute, zip(ids, jobs), chunksize=2))
            for (spec, _, z, file, out), score in zip(
                values, np.split(replayed, len(values), axis=1)
            ):
                assert np.isfinite(score).all()
                with out.with_suffix(".tmp").open("wb") as fp:
                    np.savez(
                        fp, score=score, z=z, ids=ids, source=file_sha(file), keys=keys
                    )
                out.with_suffix(".tmp").replace(out)
                print(
                    spec,
                    fold,
                    *[round(ci(score[..., k])[0], 2) for k in (0, 7, 3)],
                    flush=True,
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["generate", "score"])
    parser.add_argument("root", type=Path)
    parser.add_argument("specs", nargs="+")
    parser.add_argument("--workers", type=int, default=20)
    args = parser.parse_args()
    if args.mode == "generate":
        for key in args.specs:
            name, step = key.split("-")
            produce(args.root, name, int(step))
    else:
        results(args.root, args.specs, args.workers)

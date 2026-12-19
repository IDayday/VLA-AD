"""One conditional planner. New, independent candidate streams under fixed labels."""
from pathlib import Path
import os, time, json, argparse
import hashlib
import numpy as np

KEYS = (239, 91, 137)
MODELS = ("D0", "neg", "High")
ROOT = Path(os.environ["P1"])
QROOT = Path(os.environ["QROOT"])


def file_sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for data in iter(lambda: f.read(1 << 22), b""):
            h.update(data)
    return h.hexdigest()


def checkpoint(name, epoch):
    path = (
        (QROOT if name == "High" else ROOT)
        / "sota"
        / ("D0-19" if name == "High" else name + "-19")
    )
    stem = f"epoch{epoch:03d}-step{epoch*665}"
    config = path / (stem + "-full.json")
    if not config.exists():
        config = path / (stem + "-weights.json")
    a = json.loads(config.read_text())
    ck = config.with_suffix(".ckpt")
    assert a["file"] == ck.name and a["epoch"] == epoch and a["step"] == epoch * 665
    assert a["bytes"] == ck.stat().st_size and a["sha256"] == file_sha(ck)
    return ck, a["sha256"]


def cohort():
    with np.load(ROOT / "curves/20/D0-19/private.npz") as a:
        ids = a["row"][a["turn"] == 0]
        fold = a["fold"][a["turn"] == 0]
    assert len(ids) == len(set(ids)) == 384
    order = np.argsort(fold, kind="stable")
    ids, fold = ids[order], fold[order]
    assert (fold[:128] == 1).all() and (fold[128:] == 2).all()
    g = np.load(ROOT / "design/group.npy")
    split = np.load(ROOT / "design/split.npy")
    assert np.all(split[ids] == 1) and not set(g[ids]) & set(g[split == 0])
    assert (
        len(set(g[ids])) == 25
        and len(set(g[ids[:128]])) == 12
        and len(set(g[ids[128:]])) == 13
    )
    return ids


def draw(model, x, token, verify):
    import torch, curve
    from intent_model import request, route
    from unittest.mock import patch

    h = model.action_head
    pi = route(model, x).softmax(1)[0].cpu().numpy()
    hidden = x["last_hidden_state"]
    context = h._prepare_dit_context(
        hidden, curve.inputs(x), training=False, allow_target_tokens=False
    )
    latents = np.stack(
        [
            curve.rng(token, k, "bridge-independent").standard_normal(
                (8, 16, 6, 8, 3), dtype=np.float32
            )
            for k in KEYS
        ]
    )
    assert np.unique(latents.reshape(-1, 6 * 8 * 3), axis=0).shape[0] == 384
    z = torch.arange(8, device="cuda").repeat_interleave(16).repeat(len(KEYS))
    e = torch.from_numpy(latents).reshape(384, 6, 8, 3).cuda()
    plans = []

    def solve(j, count, cache):
        from contextlib import nullcontext

        def expand(a):
            return a.expand(count, *a.shape[1:])

        ai = curve.inputs({k: expand(v) for k, v in x.items()})
        u = e[j : j + count].transpose(0, 1).contiguous()
        stream = iter(u[1:].unbind(0))
        c = {
            k: expand(v) if torch.is_tensor(v) and v.ndim and v.shape[0] == 1 else v
            for k, v in context.items()
        }
        with request(z[j : j + count]), patch.object(
            torch, "randn_like", side_effect=lambda v: next(stream).clone()
        ) as hook:
            with patch.object(
                h, "_prepare_dit_context", return_value=c
            ) if cache else nullcontext():
                p = h.get_action(
                    expand(hidden), ai, init_actions=u[0].clone()
                ).pred_traj
            assert hook.call_count == 5 and p.shape == (count, 8, 3)
        return p

    for j in range(0, 384, 32):
        plans.append(solve(j, 32, True))
    plans = torch.cat(plans)
    checks = []
    if verify:
        for j in [0, 47, 112, 131, 191, 225, 291, 372]:
            single = solve(j, 1, False)
            torch.testing.assert_close(single[0], plans[j], rtol=1.0e-4, atol=2.0e-4)
            checks.append(float((single[0] - plans[j]).abs().max()))
    assert torch.isfinite(plans).all()
    return (
        pi,
        plans.cpu().numpy().reshape(3, 8, 16, 8, 3),
        checks,
        hashlib.sha256(latents.tobytes()).hexdigest(),
    )


def main(work, name, epoch, rank, world, probe):
    import torch, curve
    from intent_model import create

    start = time.monotonic()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    assert name in MODELS and 0 <= rank < world <= 32
    dest = work / ("probe" if probe else name)
    dest.mkdir(parents=True, exist_ok=True)
    file = dest / f"part{rank:02d}.npz"
    if file.exists():
        with np.load(file) as src:
            assert (
                src["name"] == name
                and src["world"] == world
                and src["epoch"] == epoch
                and src["code"] == file_sha(Path(__file__))
            )
        return
    path, sha = checkpoint(name, epoch)
    model = create("D0" if name == "High" else name, "stage2")
    weight = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(
        {k.removeprefix("agent."): v for k, v in weight["state_dict"].items()},
        strict=True,
    )
    del weight
    model.cuda().eval()
    ids = cohort()[rank::world]
    if probe:
        ids = ids[:2]
    token = np.load(Path(os.environ["NAV8"]) / "tokens.npy")
    start_compute = time.monotonic()
    rows = []
    with torch.inference_mode():
        for j, i in enumerate(ids):
            t = str(token[i])
            rows.append(draw(model, curve.read(i, t), t, j == 0 or probe))
    pi, p, checks, eps = zip(*rows)
    assert len(rows) == len(ids)
    elapsed = time.monotonic() - start_compute
    with file.with_suffix(".partial").open("wb") as f:
        np.savez(
            f,
            ids=ids,
            keys=KEYS,
            pi=pi,
            p=p,
            checks=sum(checks, []),
            eps=eps,
            name=name,
            world=world,
            epoch=epoch,
            sha=sha,
            code=file_sha(Path(__file__)),
            compute=elapsed,
            total=time.monotonic() - start,
        )
    file.with_suffix(".partial").replace(file)
    print(name, rank, len(ids), round(elapsed, 2), max(sum(checks, [])), flush=True)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("work", type=Path)
    a.add_argument("name", choices=MODELS)
    for key in ("epoch", "rank", "world"):
        a.add_argument(key, type=int)
    a.add_argument("--probe", action="store_true")
    main(**vars(a.parse_args()))

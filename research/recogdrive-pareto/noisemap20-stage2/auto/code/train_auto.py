"""Paired preferred demonstrations, either explicit twice or explicit and autonomous."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import time
import numpy as np
import torch
from curve import inputs
from intent_model import create, request
from export_bridge import checkpoint
from prepare import NAV, EPOCHS, digest, sha

NORM = 1.0
SEED = 155179
LEARNING_RATE = 1 / 30000


class Features:
    def __init__(self):
        base = Path(os.environ["FEATURE_LOCAL"])
        tokens = np.load(NAV / "tokens.npy")
        self.tokens = tokens
        assert digest(tokens) == (base / "complete").read_text()
        self.h = np.memmap(
            base / "vision.dat",
            mode="c",
            dtype=np.uint16,
            shape=(len(tokens), 2800, 1536),
        )
        self.s = np.memmap(
            base / "small.dat", mode="c", dtype="float32", shape=(len(tokens), 24)
        )
        self.plan = np.load(NAV / "plan.npy", mmap_mode="r")

    def get(self, i):
        h = torch.from_numpy(self.h[i]).view(torch.bfloat16).cuda().float()
        s = torch.from_numpy(self.s[i]).cuda()
        return dict(
            last_hidden_state=h,
            history_trajectory=s[:, :12].reshape(-1, 4, 3),
            high_command_one_hot=s[:, 12:16],
            status_feature=s[:, 16:],
        )


def material(root):
    record = json.loads((root / "teacher.json").read_bytes())
    assert record["file"] == sha(root / "teacher.npz")
    assert record["protocol"] == sha(Path(__file__).with_name("protocol.md"))
    with np.load(root / "teacher.npz") as f:
        a = dict(f)
    assert {k: digest(v) for k, v in a.items()} == record["fingerprint"]
    return a, record


def batch(mat, features, epoch, offset, arm):
    take = mat["perm"][epoch, offset : offset + 32]
    n = len(take)
    idx = mat["ids"][take]
    cond = mat["z"][take]
    auto = np.full(n, 8) if arm == "joint" else cond
    chosen = mat["y"][epoch, take]
    r = slice(offset * 2, (offset + n) * 2)
    ids = mat["tr"][epoch, r]
    obs = mat["labels"][epoch, r]
    old = features.plan[mat["plan"][epoch, r]]
    # Same random ordering, timestep and noise on every sample between runs.
    order = np.random.default_rng([SEED, epoch, offset]).permutation(4 * n)
    i = np.r_[idx, idx, ids][order]
    z = np.r_[cond, auto, obs][order]
    a = np.concatenate([chosen, chosen, old])[order]
    assert len(i) in (128, 72) and a.shape == (len(i), 8, 3)
    return i, z, a


def frozen(a):
    h = hashlib.sha256()
    for k, p in a.named_parameters():
        if not p.requires_grad:
            h.update(k.encode())
            h.update(p.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def atom(dst, value):
    t = dst.with_suffix(".part")
    if dst.suffix == ".json":
        t.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    else:
        torch.save(value, t)
    t.replace(dst)


def loss(h, feat, i, z, a, step, amp):
    count = len(i)
    step_loss = []
    for j in range(0, count, 16):
        sub = slice(j, j + 16)
        features = feat.get(i[sub])
        data = inputs(features)
        data["action"] = torch.as_tensor(a[sub], dtype=torch.float32, device="cuda")
        prompts = torch.as_tensor(z[sub], dtype=torch.long, device="cuda")
        torch.manual_seed(SEED + step * 11 + j // 16)
        with (
            request(prompts),
            torch.autocast(
                device_type="cuda", dtype=torch.float16, cache_enabled=False
            ),
        ):
            out = h(features["last_hidden_state"], data)
            value = out["loss"]
            assert value.ndim == 0 and "diffusion_loss" in out
            v = value.float() * (len(prompts) / count)
        step_loss.append(v.detach())
        amp.scale(v).backward()
    return torch.stack(step_loss).sum()


def update(h, opt, trainable, scaler, feat, items, step, joint):
    t = time.monotonic()
    for attempt in range(12):
        opt.zero_grad(set_to_none=True)
        value = loss(h, feat, *items, step, scaler)
        scaler.unscale_(opt)
        tensor = h.model.timestep_encoder.intent.weight
        norms = tensor.grad.detach().float().norm(dim=-1)
        total = torch.nn.utils.clip_grad_norm_(trainable, NORM)
        if not torch.isfinite(total):
            scaler.update()
            continue
        assert torch.isfinite(value)
        assert not any(p.grad is not None for p in h.route.parameters())
        assert (norms[-1] > 0).item() == joint
        scaler.step(opt)
        scaler.update()
        torch.cuda.synchronize()
        r = dict(
            step=step,
            count=len(items[0]),
            loss=float(value),
            norm=float(total),
            grad8=float(norms[-1]),
            ordinary_grad=float(norms[:8].sum()),
            skipped=attempt,
            scale=scaler.get_scale(),
            seconds=time.monotonic() - t,
        )
        return r
    raise RuntimeError("Non-finite gradients after lowering the scale.")


def train(root, arm, probe):
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    m, info = material(root)
    ck, weight = checkpoint("D0", 50)
    a = create("D0", "stage2")
    s = torch.load(ck, map_location="cpu", weights_only=False)["state_dict"]
    a.load_state_dict({k.removeprefix("agent."): v for k, v in s.items()}, strict=True)
    del s
    a.cuda().train()
    h = a.action_head
    h.route.requires_grad_(False)
    enc = h.model.timestep_encoder.intent
    assert (
        enc.weight[8].abs().max() == 0
        and enc.padding_idx == 8
        and enc.weight.requires_grad
    )
    enc.padding_idx = None
    base = frozen(a)
    params = [p for p in a.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(
        params, lr=LEARNING_RATE, betas=(0.9, 0.999), weight_decay=0.0001, foreach=False
    )
    scaler = torch.cuda.amp.GradScaler(init_scale=256.0, growth_interval=2048)
    feat = Features()
    folder = root / ("probe" if probe else "training") / arm
    folder.mkdir(exist_ok=True, parents=True)
    cfg = dict(
        arm=arm,
        teacher=info["file"],
        protocol=info["protocol"],
        start=weight,
        frozen=base,
        seed=SEED,
        inputs=info["inputs"],
        generator=info["source"],
        code=sha(Path(__file__)),
        epochs=EPOCHS,
        steps_per_epoch=math.ceil(len(m["ids"]) / 32),
        lr=LEARNING_RATE,
        clip=NORM,
        optimizer="AdamW",
        decay=0.0001,
        betas=[0.9, 0.999],
        batch=128,
        micro=16,
        parameters=sum(p.numel() for p in params),
        probe=probe,
    )
    spec = folder / "config.json"
    if spec.is_file():
        assert json.loads(spec.read_bytes()) == cfg
    else:
        atom(spec, cfg)
    start = 0
    cur = folder / "rolling.pt"
    report = []
    if cur.exists():
        obj = torch.load(cur, map_location="cpu", weights_only=True)
        assert cfg == obj["cfg"]
        a.load_state_dict(obj["params"], strict=True)
        opt.load_state_dict(obj["opt"])
        scaler.load_state_dict(obj["scale"])
        report = obj["history"]
        start = report[-1]["step"]
        assert start == len(report) and frozen(a) == base
        del obj
    begin = time.monotonic()
    total = 3 if probe else cfg["steps_per_epoch"] * EPOCHS
    for j in range(start, total):
        e, offset = divmod(j, cfg["steps_per_epoch"])
        items = batch(m, feat, e, offset * 32, arm)
        r = update(h, opt, params, scaler, feat, items, j + 1, arm == "joint")
        r.update(epoch=e + 1, peak_gib=torch.cuda.max_memory_allocated() / 2**30)
        report.append(r)
        if j == start or (j + 1) % 20 == 0:
            print(
                arm,
                j + 1,
                round(time.monotonic() - begin, 2),
                {
                    k: round(r[k], 6)
                    for k in ("loss", "norm", "grad8", "peak_gib", "seconds")
                },
                flush=True,
            )
        if (j + 1) % 52 == 0 or j + 1 == total:
            assert frozen(a) == base
            if (j + 1) % cfg["steps_per_epoch"] == 0 or probe:
                dst = folder / f"epoch{e + 1}.ckpt"
                atom(
                    dst,
                    dict(
                        state_dict={
                            "agent." + k: v.cpu() for k, v in a.state_dict().items()
                        },
                        step=j + 1,
                    ),
                )
                r["weights"] = sha(dst)
            atom(folder / "trace.json", report)
            atom(
                cur,
                dict(
                    cfg=cfg,
                    params=a.state_dict(),
                    opt=opt.state_dict(),
                    scale=scaler.state_dict(),
                    history=report,
                ),
            )
    assert frozen(a) == base and len(report) == total
    assert (enc.weight[8].abs().max() > 0).item() == (arm == "joint")
    end = dict(
        steps=total,
        frames=sum(x["count"] for x in report),
        seconds=sum(x["seconds"] for x in report),
        overflows=sum(x["skipped"] for x in report),
        final=report[-1]["weights"],
        frozen=frozen(a),
        auto_norm=float(enc.weight[8].detach().norm()),
        resume=sha(cur),
    )
    if not probe:
        assert end["frames"] == 106272 and total == 832
    atom(folder / "done.json", end)
    print(arm, "complete", end["steps"], end["seconds"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("arm", choices=["joint", "explicit"])
    p.add_argument("--probe", action="store_true")
    train(**vars(p.parse_args()))

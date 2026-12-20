"""Finish epoch 60 after checking the original epoch-59 optimizer, schedule and unchanged trace."""

import argparse
import hashlib
import json
import os
import time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch
import numpy as np
import torch
from torch.utils.data import DistributedSampler
from intent_model import create, request
from generator_table import sha, digest, load, P1, NAV
from export_bridge import checkpoint

ARMS = ("G0", "G1", "G2")
EPOCH_STEPS = 665
RANKS = 8
LOCAL = 16
START = 50


def put(path, data):
    temp = path.with_suffix(".tmp")
    if path.suffix == ".json":
        temp.write_text(json.dumps(data, allow_nan=False, indent=2) + "\n")
    else:
        torch.save(data, temp)
    temp.replace(path)


def stable_hash(state):
    h = hashlib.sha256()
    for k in sorted(state):
        h.update(k.encode() + b"\0")
        h.update(
            state[k]
            .detach()
            .cpu()
            .contiguous()
            .view(-1)
            .view(torch.uint8)
            .numpy()
            .tobytes()
        )
    return h.hexdigest()


def data_order(epoch, seed, n):
    # Original DistributedSampler over the canonical train rows, padded by three.
    batches = []
    for rank in range(RANKS):
        sampler = DistributedSampler(
            range(n),
            num_replicas=RANKS,
            rank=rank,
            shuffle=True,
            seed=seed,
            drop_last=False,
        )
        sampler.set_epoch(epoch)
        batches.append(np.asarray(list(sampler), dtype=np.int32))
    cube = np.stack(batches, 0)
    actual = cube.T.reshape(-1)
    g = torch.Generator()
    g.manual_seed(seed + epoch)
    ref = torch.randperm(n, generator=g).numpy()
    np.testing.assert_array_equal(actual[:n], ref)
    np.testing.assert_array_equal(actual[n:], ref[:3])
    assert cube.shape == (8, 10639)
    return cube


def step_seeds(seed, epoch, step):
    return (
        10000000 * seed
        + epoch * 10000
        + step * RANKS
        + np.arange(RANKS, dtype=np.int64)
    )


class Data:
    def __init__(self, src, arm):
        meta = json.loads((src / "table.json").read_bytes())
        assert sha(src / "targets.npz") == meta["table"]
        assert meta["code"] == sha(Path(__file__).with_name("generator_table.py"))
        assert meta["protocol"] == sha(Path(__file__).with_name("design.md"))
        with np.load(src / "targets.npz") as f:
            self.rows, self.z, self.target = (f[k] for k in ("rows", "z", arm))
        for k, v in zip(("rows", "z", arm), (self.rows, self.z, self.target)):
            assert digest(v) == meta["fingerprints"][k]
        self.seed = meta["seed"]
        self.meta = meta
        assert self.seed == 19
        label = load("label")
        np.testing.assert_array_equal(self.z, label[self.target])
        np.testing.assert_array_equal(self.rows, np.flatnonzero(load("split") == 0))
        off = load("offset", NAV)
        assert (
            (self.target >= off[self.rows]) & (self.target < off[self.rows + 1])
        ).all()
        self.tokens = load("tokens", NAV)
        self.plan = load("plan", NAV)
        root = Path(os.environ["FEATURE_LOCAL"])
        assert (
            digest(self.tokens)
            == (root / "complete").read_text()
            == meta["sources"]["tokens"]
        )
        self.vision = np.memmap(
            root / "vision.dat",
            mode="c",
            dtype=np.uint16,
            shape=(len(self.tokens), 2800, 1536),
        )
        self.state = np.memmap(
            root / "small.dat", mode="c", dtype="float32", shape=(len(self.tokens), 24)
        )
        self.order = [data_order(e, self.seed, len(self.rows)) for e in range(50, 60)]
        self.schedule = digest(np.stack(self.order))

    def batch(self, k):
        # k is a zero-based step in the continuation.
        e, j = divmod(k, EPOCH_STEPS)
        idx = self.order[e][:, j * LOCAL : (j + 1) * LOCAL].ravel()
        ids = self.rows[idx]
        labels = self.z[e, idx].astype(np.int64)
        targets = self.plan[self.target[e, idx]]
        seeds = step_seeds(self.seed, e + START, j)
        v = torch.from_numpy(self.vision[ids]).view(torch.bfloat16)
        return ids, labels, targets, seeds, v, self.state[ids]


def frozen(agent):
    return stable_hash(
        {k: v for k, v in agent.named_parameters() if not v.requires_grad}
    )


def to_gpu(v, s, z, target):
    history = s[:, :12].view(-1, 4, 3)
    x = dict(
        last_hidden_state=v,
        history_trajectory=history,
        high_command_one_hot=s[:, 12:16],
        status_feature=s[:, 16:],
        valid_len=torch.full((len(v),), 2800, device="cuda", dtype=torch.long),
    )
    y = dict(trajectory=target, z=z)
    return x, y


def one(agent, batch, scaler, tokens):
    ids, labels, plans, seeds, v, s = batch
    count = len(ids)
    assert count in (128, 120) and v.dtype == torch.bfloat16
    state = torch.as_tensor(s, dtype=torch.float32, device="cuda")
    prompt = torch.as_tensor(labels, dtype=torch.long, device="cuda")
    targets = torch.as_tensor(plans, dtype=torch.float32, device="cuda")
    noise = []
    ts = []
    rand = torch.randn_like
    sample = agent.action_head.sample_time

    def noisy(*a, **kw):
        b = rand(*a, **kw)
        noise.append(b.detach())
        return b

    def instant(*a, **kw):
        b = sample(*a, **kw)
        ts.append(b.detach())
        return b

    losses = []
    micro = count // RANKS
    with (
        patch.object(torch, "randn_like", noisy),
        patch.object(agent.action_head, "sample_time", instant),
    ):
        for r in range(RANKS):
            cut = slice(r * micro, (r + 1) * micro)
            x, y = to_gpu(v[cut].cuda(), state[cut], prompt[cut], targets[cut])
            torch.manual_seed(int(seeds[r]))
            with (
                request(y["z"]),
                torch.autocast("cuda", dtype=torch.float16, cache_enabled=False),
            ):
                prediction = agent.forward(x, y, tokens[ids[cut]].tolist())
                obj = agent.compute_loss(x, y, prediction)
                value = obj if torch.is_tensor(obj) else obj["loss"]
                assert value.ndim == 0 and "diffusion_loss" in prediction
                loss = value.float() / RANKS
            losses.append(loss.detach())
            scaler.scale(loss).backward()
    assert len(noise) == len(ts) == RANKS
    eps = torch.cat(noise)
    steps = torch.cat(ts)
    assert steps.shape == (count,) and eps.shape[0] == count
    return (
        torch.stack(losses).sum(),
        digest(eps.contiguous().view(torch.uint8).cpu().numpy()),
        digest(steps.cpu().numpy()),
    )


def update(agent, opt, scaler, data, batch):
    t0 = time.monotonic()
    params = [v for v in agent.action_head.parameters() if v.requires_grad]
    ids, labels, _, seeds, *_ = batch
    trial = None
    for attempt in range(16):
        opt.zero_grad(set_to_none=True)
        loss, eps, steps = one(agent, batch, scaler, data.tokens)
        if trial:
            assert trial == (eps, steps)
        trial = eps, steps
        scaler.unscale_(opt)
        assert all(p.grad is None for p in agent.action_head.route.parameters())
        g = agent.action_head.model.timestep_encoder.intent.weight.grad
        norm = torch.nn.utils.clip_grad_norm_(params, 1.0)
        if not torch.isfinite(norm):
            scaler.update()
            continue
        assert torch.isfinite(loss) and g[8].abs().max() == 0
        scaler.step(opt)
        scaler.update()
        torch.cuda.synchronize()
        return dict(
            count=len(ids),
            rows=digest(ids),
            requests=digest(labels),
            seeds=digest(seeds),
            noise=eps,
            times=steps,
            loss=float(loss),
            norm=float(norm),
            retries=attempt,
            scale=scaler.get_scale(),
            lr=opt.param_groups[0]["lr"],
            seconds=time.monotonic() - t0,
        )
    raise RuntimeError("No finite gradient after loss scaling")


def link(origin, dest):
    if not dest.exists():
        os.link(origin, dest)
    assert dest.samefile(origin)


def expose(src, arm):
    prior = src / "train" / arm
    work = src / "final" / arm
    receipt = json.loads((work / "done.json").read_bytes())
    assert receipt["steps"] == 6650 and receipt["frames"] == 851120
    assert receipt["trace"] == sha(work / "trace.json")
    verify = json.loads((work / "epoch60.json").read_bytes())
    assert verify["sha"] == sha(work / "epoch60.ckpt") and verify["step"] == 39900
    assert (
        receipt["lr"]
        == json.loads((work / "resume.json").read_bytes())["lr_after_epoch"]
    )
    for ext in ("ckpt", "json"):
        link(work / f"epoch60.{ext}", prior / f"epoch60.{ext}")


def train(src, arm, probe=None):
    torch.set_num_threads(1)
    torch.manual_seed(19)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    assert probe is None
    prior = src / "train" / arm
    work = src / "final" / arm
    work.mkdir(parents=True, exist_ok=True)
    assert not (work / "done.json").exists()
    data = Data(src, arm)
    _, sha50 = checkpoint("D0", START)
    current = work / "rolling.pt"
    initial = prior / "rolling.pt"
    assert initial.is_file()
    oldcfg = json.loads((prior / "config.json").read_bytes())
    for ext in ("ckpt", "json"):
        link(prior / f"epoch55.{ext}", work / f"epoch55.{ext}")
    obj = torch.load(
        current if current.exists() else initial, weights_only=False, map_location="cpu"
    )
    k0 = int(obj["global_step"]) - EPOCH_STEPS * START
    assert 5985 <= k0 <= 6650 and (current.exists() or k0 == 5985)
    a = create("D0", "stage2")
    a.load_state_dict(
        {k.removeprefix("agent."): v for k, v in obj["state_dict"].items()}, strict=True
    )
    a.cuda().train()
    cfg = a.get_optimizers()
    opt, sched = cfg["optimizer"], cfg["lr_scheduler"]
    scaler = torch.amp.GradScaler("cuda")
    assert len(opt.param_groups) == 1 and isinstance(opt, torch.optim.AdamW)
    opt.load_state_dict(obj["optimizer_states"][0])
    sched.load_state_dict(obj["lr_schedulers"][0])
    scaler.load_state_dict(obj["MixedPrecision"])
    params = opt.param_groups[0]["params"]
    assert len(opt.state) == len(params) == 333
    assert [id(p) for p in params] == [
        id(p) for p in a.action_head.parameters() if p.requires_grad
    ]
    for param in params:
        assert (
            opt.state[param]["exp_avg"].shape
            == param.shape
            == opt.state[param]["exp_avg_sq"].shape
        )
    assert sched.last_epoch == START + k0 // EPOCH_STEPS
    assert sched.get_last_lr()[0] == opt.param_groups[0]["lr"]
    hist = [
        json.loads(line)
        for line in (P1 / "formal/D0-19/progress.jsonl").read_text().splitlines()
        if line.strip()
    ]
    original = {}
    for rec in hist:
        if rec["phase"] == "train" and 51 <= rec["epoch"] <= 60:
            # Lightning may report the already advanced scheduler on an epoch boundary.
            if rec["step"] < rec["epoch"] * EPOCH_STEPS:
                assert rec["step"] > (rec["epoch"] - 1) * EPOCH_STEPS
                assert original.setdefault(rec["epoch"], rec["lr"]) == rec["lr"]
    assert len(original) == 10
    rollover = [
        r
        for r in hist
        if r["phase"] == "train" and r["epoch"] == 60 and r["step"] == 39900
    ]
    assert len(rollover) == 1 and rollover[0]["lr"] == oldcfg["lr_schedule"]["60"]
    next_epoch = [
        r["lr"]
        for r in hist
        if r["phase"] == "train" and r["epoch"] == 61 and 39900 < r["step"] < 40565
    ]
    assert (
        next_epoch
        and set(next_epoch) == {rollover[0]["lr"]}
        and next_epoch[0] != original[60]
    )
    a.action_head.route.requires_grad_(False)
    base = frozen(a)
    version = dict(
        source=sha50,
        epochs=[51, 60],
        arm=arm,
        seed=data.seed,
        shape=data.meta["shape"],
        targets=data.meta["table"],
        slots=data.meta["fingerprints"][arm],
        order=data.schedule,
        z=data.meta["fingerprints"]["z"],
        code=sha(__file__),
        frozen=base,
        optimizer_tensors=len(params),
        per_device=16,
        virtual_world=8,
        global_batch=128,
        clip=1.0,
        precision="16-mixed",
        lr_schedule=original,
    )
    trace = []
    old = dict(
        oldcfg, lr_schedule={int(t): lr for t, lr in oldcfg["lr_schedule"].items()}
    )
    assert old["code"] == sha(Path(__file__).with_name("train_g.py"))
    assert (
        dict(
            old,
            code=version["code"],
            lr_schedule={**old["lr_schedule"], 60: original[60]},
        )
        == version
    )
    earlier = json.loads((prior / "trace.json").read_bytes())
    assert (
        len(earlier) == 5985
        and earlier[-1]["step"] == 5985
        and earlier[-1]["epoch"] == 59
    )
    trace = obj["trace"]
    assert len(trace) == k0 and trace[:5985] == earlier
    if not current.exists():
        assert (
            obj["version"] == old and obj["global_step"] == 39235 and obj["epoch"] == 58
        )
        assert sched.last_epoch == 59 and opt.param_groups[0]["lr"] == original[60]
        receipt = dict(
            arm=arm,
            steps_before=5985,
            global_step=39235,
            state=sha(initial),
            config=sha(prior / "config.json"),
            trace=sha(prior / "trace.json"),
            frozen=base,
            optimizer_tensors=len(params),
            lr_at_resume=opt.param_groups[0]["lr"],
            lr_after_epoch=next_epoch[0],
            checked_interior=sum(
                r["phase"] == "train" and r["epoch"] == 60 and 39235 < r["step"] < 39900
                for r in hist
            ),
            original_code=old["code"],
            code=version["code"],
        )
        put(work / "resume.json", receipt)
        put(work / "config.json", version)
    else:
        assert obj["version"] == version and k0 >= 6000
    del obj
    end = probe or 6650
    t0 = time.monotonic()
    print("ready", arm, k0, "epochs", START + 1, "to", 60, flush=True)
    with ThreadPoolExecutor(1) as reader:
        task = reader.submit(data.batch, k0) if k0 < end else None
        for k in range(k0, end):
            e, j = divmod(k, EPOCH_STEPS)
            assert (
                sched.last_epoch == START + e
                and opt.param_groups[0]["lr"] == original[START + 1 + e]
            )
            batch = task.result(timeout=240)
            task = reader.submit(data.batch, k + 1) if k + 1 < end else None
            row = update(a, opt, scaler, data, batch)
            del batch
            done = k + 1
            row.update(
                epoch=START + 1 + e,
                step=done,
                elapsed=time.monotonic() - t0,
                peak=torch.cuda.max_memory_allocated() / 2**30,
            )
            trace.append(row)
            if done <= 3 or done % 25 == 0 or done == end:
                print(
                    arm,
                    done,
                    round(row["loss"], 6),
                    round(row["norm"], 5),
                    round(row["seconds"], 3),
                    round(row["elapsed"], 2),
                    round(row["peak"], 2),
                    row["retries"],
                    flush=True,
                )
            epoch_end = done % EPOCH_STEPS == 0
            if epoch_end:
                sched.step()
                assert frozen(a) == base
            if epoch_end or done % 125 == 0 or done == end:
                state = {
                    "agent." + n: v.detach().cpu() for n, v in a.state_dict().items()
                }
                info = dict(
                    state_dict=state,
                    epoch=e + START,
                    global_step=START * EPOCH_STEPS + done,
                    version=version,
                )
                if epoch_end and row["epoch"] in (55, 60):
                    dst = work / f"epoch{row['epoch']}.ckpt"
                    put(dst, info)
                    put(
                        dst.with_suffix(".json"),
                        dict(sha=sha(dst), step=info["global_step"], frozen=base),
                    )
                if not probe:
                    put(
                        current,
                        dict(
                            **info,
                            optimizer_states=[opt.state_dict()],
                            lr_schedulers=[sched.state_dict()],
                            MixedPrecision=scaler.state_dict(),
                            trace=trace,
                        ),
                    )
                put(work / "trace.json", trace)
                del state, info
    assert frozen(a) == base and len(trace) == end
    put(
        work / "done.json",
        dict(
            steps=end,
            frames=sum(k["count"] for k in trace),
            overflows=sum(k["retries"] for k in trace),
            config=sha(work / "config.json"),
            frozen=base,
            trace=sha(work / "trace.json"),
            final_model=stable_hash(a.state_dict()),
            lr=sched.get_last_lr()[0],
        ),
    )
    print("completed", arm, end, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("src", type=Path)
    p.add_argument("arm", choices=ARMS)
    args = p.parse_args()
    if not (args.src / "final" / args.arm / "done.json").is_file():
        train(args.src, args.arm)
    expose(args.src, args.arm)

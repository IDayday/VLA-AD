"""DSW post-training pilot. Never loads a private C2 policy or updates any SFT file."""

import argparse
from pathlib import Path
import hashlib
import json
import os
import time
import torch
from pilot_data import Reader
from pipeline import Pipeline
from sharing import sample, optimize
from grading import loss, objective, terms
from intent_grpo import choose, build
from parity import device
from preflight import fingerprint
from samplers import source
from export_bridge import file_sha


def atom(path, obj):
    temp = path.with_suffix(".part")
    if path.suffix == ".json":
        temp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    else:
        torch.save(obj, temp)
    temp.replace(path)


def actor(a):
    return {
        "agent." + k: v.detach().cpu()
        for k, v in a.state_dict().items()
        if not k.startswith(("action_head.old_policy.", "action_head.behavior_policy."))
    }


def prepare(a, pipe, i, n):
    # Seeds depend on global frame position and never on arm, score or restart.
    h = a.action_head
    tokens, pre, features = pipe.take(i)
    records = []
    futures = []
    for k in (0, 2):
        x = device(features[k // 2].result(timeout=180))
        z = choose(a, x)
        generator = torch.Generator(device="cuda").manual_seed(191091 + i + k)
        noise = torch.randn(2, 17, 6, 8, 3, device="cuda", generator=generator)
        ch, p = sample(h, x, z, noise[:, :16])
        futures.extend(pipe.post(k, p, tokens, pre))
        records.append((x, z, ch, p, noise[:, 16:]))
    if i + 4 < n:
        pipe.start(i + 4)
    # Both CPU submissions precede the frozen teacher and reference network.
    teach = [sample(h.old_policy, x, z, e)[0] for x, z, _, _, e in records]
    return records, teach, pre, futures, tokens


def train_four(a, pipe, i, n):
    h = a.action_head
    records, teachers, pre, futures, tokens = prepare(a, pipe, i, n)
    tables = []
    wait = 0.0
    for j, ((x, z, ch, p, _), teacher) in enumerate(zip(records, teachers)):
        stats = terms(h, x, z, ch, teacher)
        if j == 0:
            before = time.monotonic()
            values = pipe.join(pre, futures, tokens)
            wait = time.monotonic() - before
        s = values[2 * j : 2 * j + 2]
        adv, rew, gate = objective(h, p, s)
        batch_loss, pg, kl, bc = loss(h, stats, adv)
        (batch_loss / 32.0).backward()
        with torch.no_grad():
            matched = (
                (s[..., 8] == z[:, None]) if z is not None else torch.zeros_like(gate)
            )
            f = s[..., 7] > 0
            plus = adv.view_as(gate) > 1e-7
            low = rew.std(dim=1) < 0.02
            vals = torch.stack(
                [
                    batch_loss,
                    pg,
                    kl,
                    bc,
                    s[..., 0].mean(),
                    f.float().mean(),
                    (matched & f).float().mean(),
                    (s[..., 0] * s[..., 7]).mean(),
                    s[..., 3].mean(),
                    gate.float().mean(),
                    (gate & ~f).float().mean(),
                    (plus & ~f).float().mean(),
                    plus.float().mean(),
                    (plus & matched & f).float().mean(),
                    low.float().mean(),
                    (adv.view_as(gate).std(dim=1) < 1e-7).float().mean(),
                    rew.mean(),
                    adv.std(),
                ]
            )
            tables.append(vals.detach())
    return torch.stack(tables).mean(0), wait


COLUMNS = (
    "loss",
    "policy_loss",
    "kl",
    "bc",
    "V1",
    "F",
    "M",
    "R",
    "progress",
    "gate",
    "gate_not_F",
    "positive_not_F",
    "positive",
    "positive_M",
    "low_std",
    "no_signal",
    "reward",
    "adv_std",
)


def train(args):
    start = time.monotonic()
    torch.manual_seed(179395)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    reader = Reader()
    replay = None
    if args.arm in ("replay", "extra"):
        from rehearse import Rehearsal

        replay = Rehearsal(reader, args.arm)
    src = "D0" if replay is not None else args.arm
    limit = 128 if args.arm == "VR" or replay is not None else 192
    assert 0 < args.steps <= limit and reader.seen[: args.steps * 64].all()
    work = args.work / args.arm
    work.mkdir(parents=True, exist_ok=True)
    rows = json.loads(
        (Path(os.environ["BANK_ROOT"]) / "meta/train103.json").read_bytes()
    )
    pipe = Pipeline(reader, rows)
    path, sha = source(src, 50)
    a, settings = build(path, "D0" if src == "VR" else src, {})
    a.cuda().train()
    h = a.action_head
    h.old_policy.eval()
    h.set_frozen_modules_to_eval_mode()
    assert not any(v.requires_grad for v in h.old_policy.parameters())
    assert a._lr == 0.0001 and h._current_bc_coeff() == 0.1 and h.grpo_sample_time == 16
    params = [v for v in a.parameters() if v.requires_grad]
    if hasattr(h, "route"):
        assert not any(v.requires_grad for v in h.route.parameters())
    optim = torch.optim.AdamW(
        params, lr=0.0001, betas=(0.9, 0.95), weight_decay=0.0001, foreach=False
    )
    frozen = fingerprint(a)
    config = dict(
        arm=args.arm,
        epoch=50,
        start=sha,
        settings=settings,
        optimizer="AdamW",
        lr=0.0001,
        group=16,
        global_batch=64,
        beta=[0.9, 0.95],
        clip=1.0,
        decay=0.0001,
        steps=limit,
        draws=limit * 1024,
        order=hashlib.sha256(reader.order.tobytes()).hexdigest(),
        frozen=frozen,
        protocol=file_sha(Path(__file__).with_name("protocol.md")),
        graph=True,
        trainable=sum(v.numel() for v in params),
    )
    if replay is not None:
        config["rehearsal"] = dict(
            **replay.meta,
            coefficient=0.1,
            protocol=file_sha(Path(__file__).with_name("retention.md")),
            code=file_sha(Path(__file__).with_name("rehearse.py")),
        )
    cfg = work / "config.json"
    resume = work / "rolling.pt"
    if cfg.exists():
        assert json.loads(cfg.read_text()) == config
    else:
        atom(cfg, config)
    done = 0
    if resume.exists():
        record = torch.load(resume, weights_only=True, map_location="cpu")
        assert record["cfg"] == config
        missing, other = a.load_state_dict(
            {k.removeprefix("agent."): v for k, v in record["state_dict"].items()},
            strict=False,
        )
        assert not other and all(
            k.startswith("action_head.old_policy.") for k in missing
        )
        optim.load_state_dict(record["optimizer"])
        done = record["step"]
        assert frozen == fingerprint(a)
        del record
    print(
        "ready",
        args.arm,
        done,
        args.steps,
        round(time.monotonic() - start, 1),
        flush=True,
    )
    t0 = time.monotonic()
    try:
        with optimize(h, True) as graphs:
            for step in range(done + 1, args.steps + 1):
                began = time.monotonic()
                optim.zero_grad(set_to_none=True)
                logs = []
                wait = 0.0
                for j in range(0, 64, 4):
                    info, dt = train_four(a, pipe, (step - 1) * 64 + j, args.steps * 64)
                    logs.append(info)
                    wait += dt
                stats = torch.stack(logs).mean(0)
                assert torch.isfinite(stats).all()
                add = {}
                if replay is not None and step % 4 == 0:
                    add = replay.backward(h, params, step, 0.1)
                gn = torch.nn.utils.clip_grad_norm_(
                    params, 1.0, foreach=False, error_if_nonfinite=True
                )
                optim.step()
                torch.cuda.synchronize()
                report = {k: float(v) for k, v in zip(COLUMNS, stats.tolist())}
                if not hasattr(h, "route"):
                    report.pop("M")
                    report.pop("positive_M")
                report.update(add)
                report.update(
                    step=step,
                    grad=float(gn),
                    epoch=0,
                    seconds=time.monotonic() - began,
                    elapsed=time.monotonic() - t0,
                    wait=wait,
                    wall=time.time(),
                    arm=args.arm,
                    paired=pipe.paired,
                    fallback=pipe.fallback,
                    graph=sum(v.used for v in graphs),
                    gib=torch.cuda.max_memory_allocated() / 2**30,
                )
                if step in (1, 2, 4, 8) or step % 8 == 0:
                    print(
                        step,
                        round(report["elapsed"], 2),
                        {
                            k: round(report[k], 5)
                            for k in (
                                "V1",
                                "F",
                                "kl",
                                "loss",
                                "grad",
                                "gib",
                                "wait",
                                "seconds",
                            )
                        },
                        "cpu",
                        pipe.paired,
                        pipe.fallback,
                        flush=True,
                    )
                if step % 32 == 0 or step == args.steps:
                    assert fingerprint(a) == frozen
                    state = actor(a)
                    atom(
                        resume,
                        dict(
                            state_dict=state,
                            optimizer=optim.state_dict(),
                            step=step,
                            cfg=config,
                        ),
                    )
                    if step in (32, 64, 128, 160, 192):
                        dst = work / f"step{step}.ckpt"
                        atom(
                            dst,
                            dict(state_dict=state, step=step, source=sha, arm=args.arm),
                        )
                        report["weights"] = file_sha(dst)
                    del state
                atom(work / f"metrics{step:03}.json", report)
    finally:
        pipe.close()
    if args.steps == limit:
        atom(
            work / "complete.json",
            dict(
                step=args.steps,
                final=file_sha(work / f"step{limit}.ckpt"),
                frozen=frozen,
                optimizer=file_sha(resume),
            ),
        )
    print("committed", args.arm, args.steps, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("arm", choices=("A", "B", "D0", "VR", "replay", "extra"))
    parser.add_argument("work", type=Path)
    parser.add_argument("steps", type=int)
    train(parser.parse_args())

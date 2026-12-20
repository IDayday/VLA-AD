"""Fixed-request Stage 3. Reuses the validated accumulation, loss and scoring code."""

import argparse
import os
import time
from pathlib import Path
import json
import math
from unittest.mock import patch
import torch
import pilot_data
import pilot_train as pilot
from formal_data import (
    LocalReader,
    FrozenRequests,
    selector,
    digest,
    hash_file,
    CHECKS,
    FINAL,
    EPOCH_STEPS,
)


def build_settings(args):
    assert args.arm in ("A", "B", "D0", "FullR")
    if args.mode == "formal":
        assert args.epoch == 200
        limit = FINAL if args.arm == "FullR" else CHECKS[-1]
    else:
        assert args.epoch in (50, 100) and args.arm in ("A", "B", "D0", "FullR")
        if args.mode == "parity":
            assert args.epoch == 50 and args.arm != "FullR"
        limit = 64
    assert 0 < args.stop <= limit
    return limit


def train(args):
    start = time.monotonic()
    limit = build_settings(args)
    path = args.root / "train" / args.arm
    path.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(179395)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    reader = LocalReader()
    if args.mode == "parity":
        reader.order = pilot_data.order()
    order = reader.order
    assert len(order) >= limit * 64
    rows = json.loads(
        (Path(os.environ["BANK_ROOT"]) / "meta/train103.json").read_bytes()
    )
    pipe = pilot.Pipeline(reader, rows)
    try:
        src = "D0" if args.arm == "FullR" else args.arm
        ck, sha = pilot.source(src, args.epoch)
        a, settings = pilot.build(ck, src, {})
        a.cuda().train()
        h = a.action_head
        h.old_policy.eval()
        h.set_frozen_modules_to_eval_mode()
        assert not any(p.requires_grad for p in h.old_policy.parameters())
        assert (
            a._lr == 0.0001
            and h._current_bc_coeff() == 0.1
            and h.grpo_sample_time == 16
        )
        assert (
            h.reference_kl_coeff == 0.02
            and settings["grpo_min_sampling_denoising_std"] == 0.04
        )
        params = [p for p in a.parameters() if p.requires_grad]
        if hasattr(h, "route"):
            assert not any(p.requires_grad for p in h.route.parameters())
        heads = meta = None
        if args.arm == "FullR":
            heads, meta = selector(
                pilot_data.P1 / "route-value" / str(args.epoch) / "full",
                args.epoch,
                reader.fit,
            )
        pick = FrozenRequests(args.arm, heads)
        opt = torch.optim.AdamW(
            params, lr=0.0001, betas=(0.9, 0.95), weight_decay=0.0001, foreach=False
        )
        frozen = pilot.fingerprint(a)
        config = dict(
            arm=args.arm,
            base=src,
            mode=args.mode,
            epoch=args.epoch,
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
            order=digest(order),
            frozen=frozen,
            selector=meta,
            trainable=sum(v.numel() for v in params),
            graph=True,
            protocol=hash_file(Path(__file__).with_name("protocol.md")),
            code=hash_file(__file__),
            data=hash_file(Path(__file__).with_name("formal_data.py")),
            pilot=hash_file(pilot.__file__),
        )
        cfg = path / "config.json"
        checkpoint = path / "rolling.pt"
        if cfg.exists():
            assert json.loads(cfg.read_bytes()) == config
        else:
            pilot.atom(cfg, config)
        done = 0
        old_seconds = 0.0
        if checkpoint.exists():
            record = torch.load(checkpoint, weights_only=True, map_location="cpu")
            assert record["cfg"] == config
            missing, other = a.load_state_dict(
                {k.removeprefix("agent."): v for k, v in record["state_dict"].items()},
                strict=False,
            )
            assert not other and all(
                k.startswith("action_head.old_policy.") for k in missing
            )
            opt.load_state_dict(record["optimizer"])
            assert frozen == pilot.fingerprint(a)
            done = record["step"]
            old_seconds = record["elapsed"]
            assert 0 < done <= args.stop
            pick.observed = 64 * done
            # Restore the last metric if the process ended after replacing the optimizer file.
            pilot.atom(path / f"metrics{done:04}.json", record["metric"])
            del record
        print(
            "ready",
            args.arm,
            args.epoch,
            done,
            args.stop,
            round(time.monotonic() - start, 2),
            flush=True,
        )
        t0 = time.monotonic()
        with patch.object(pilot, "choose", pick), pilot.optimize(h, True) as graphs:
            for step in range(done + 1, args.stop + 1):
                before = time.monotonic()
                opt.zero_grad(set_to_none=True)
                logs = []
                wait = 0.0
                for j in range(0, 64, 4):
                    values, delay = pilot.train_four(
                        a, pipe, (step - 1) * 64 + j, args.stop * 64
                    )
                    logs.append(values)
                    wait += delay
                stats = torch.stack(logs).mean(0)
                assert torch.isfinite(stats).all()
                gn = torch.nn.utils.clip_grad_norm_(
                    params, 1.0, foreach=False, error_if_nonfinite=True
                )
                opt.step()
                torch.cuda.synchronize()
                report = {k: float(v) for k, v in zip(pilot.COLUMNS, stats.tolist())}
                if not hasattr(h, "route"):
                    report.pop("M")
                    report.pop("positive_M")
                report.update(pick.finish())
                report.update(
                    step=step,
                    grad=float(gn),
                    epoch=math.ceil(step / EPOCH_STEPS),
                    seconds=time.monotonic() - before,
                    elapsed=old_seconds + time.monotonic() - t0,
                    wait=wait,
                    wall=time.time(),
                    arm=args.arm,
                    paired=pipe.paired,
                    fallback=pipe.fallback,
                    graph=sum(v.used for v in graphs),
                    gib=torch.cuda.max_memory_allocated() / 2**30,
                    batch=digest(order[(step - 1) * 64 : step * 64]),
                )
                if step in (1, 2, 4, 8) or step % 16 == 0 or step in CHECKS:
                    print(
                        step,
                        *[
                            round(report[k], 6)
                            for k in (
                                "V1",
                                "F",
                                "loss",
                                "kl",
                                "grad",
                                "wait",
                                "seconds",
                                "gib",
                            )
                        ],
                        report["switches"],
                        report["paired"],
                        report["fallback"],
                        flush=True,
                    )
                retain = step in CHECKS or (args.mode != "formal" and step == args.stop)
                if step % 32 == 0 or step == args.stop or retain:
                    assert pilot.fingerprint(a) == frozen
                    state = pilot.actor(a)
                    if retain:
                        dst = path / f"step{step}.ckpt"
                        pilot.atom(
                            dst,
                            dict(
                                state_dict=state,
                                step=step,
                                source=sha,
                                arm=args.arm,
                                epoch=args.epoch,
                            ),
                        )
                        report["weights"] = hash_file(dst)
                    pilot.atom(
                        checkpoint,
                        dict(
                            state_dict=state,
                            optimizer=opt.state_dict(),
                            step=step,
                            cfg=config,
                            metric=report,
                            elapsed=report["elapsed"],
                        ),
                    )
                    del state
                pilot.atom(path / f"metrics{step:04}.json", report)
        if args.stop == limit:
            pilot.atom(
                path / "complete.json",
                dict(
                    final=hash_file(path / f"step{limit}.ckpt"),
                    frozen=frozen,
                    optimizer=hash_file(checkpoint),
                    step=limit,
                ),
            )
        print(
            "finished",
            args.arm,
            args.stop,
            round(time.monotonic() - start, 2),
            flush=True,
        )
    finally:
        pipe.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("arm", choices=["A", "B", "D0", "FullR"])
    p.add_argument("epoch", type=int)
    p.add_argument("stop", type=int)
    p.add_argument("--mode", choices=["parity", "dry", "formal"], required=True)
    train(p.parse_args())

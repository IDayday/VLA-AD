"""Fixed-request GRPO rank. Use via local_group.py on a single host."""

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
    EPOCH_STEPS,
)

import socket
import hashlib
import numpy as np
from local_group import CAP, packet
from post_train import build_settings


class LocalTeam:
    """All workers see the same summed gradient, but only worker zero writes a checkpoint."""

    def __init__(self, args, params, config, done):
        self.conn = socket.socket(fileno=args.fd)
        self.conn.settimeout(1900)
        self.p = args.size
        self.i = args.rank
        self.chunk = 64 // args.size
        self.params = params
        n = sum(p.numel() for p in params)
        assert n == config["trainable"] and self.p in (2, 4, 8) and 0 <= self.i < self.p
        assert all(p.dtype == torch.float32 for p in params)
        self.call(
            "start",
            [
                n,
                done,
                args.stop,
                hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest(),
                weights(params),
            ],
        )
        self.mem = torch.from_file(
            str(args.buf / "grad"),
            shared=True,
            size=(self.p + 1) * n,
            dtype=torch.float32,
        ).view(self.p + 1, n)

    def call(self, tag, obj):
        msg = packet([tag, obj])
        assert self.conn.send(msg) == len(msg)
        answer = self.conn.recv(CAP)
        if not answer:
            raise RuntimeError("reduction process closed")
        return json.loads(answer)

    @torch.no_grad()
    def reduce(self, pick, stats, step, wait, pipe, graphs):
        params = [p for p in self.params if p.grad is not None]
        flat = torch.cat([p.grad.reshape(-1) for p in params])
        n = flat.numel()
        self.mem[self.i, :n].copy_(flat)
        if n < self.mem.size(1):
            self.mem[self.i, n:].zero_()
        del flat
        assert pick.count == self.chunk

        def codes(trees):
            return torch.cat(trees).cpu().tolist() if trees else [-1] * self.chunk

        meta = dict(
            step=step,
            mask=hashlib.sha256(
                bytes(p.grad is not None for p in self.params)
            ).hexdigest(),
            native=codes(pick.base),
            requests=codes(pick.wanted),
            direct_checks=pick.matched,
            stats=stats.tolist(),
            wait=wait,
            paired=pipe.paired,
            fallback=pipe.fallback,
            graph=sum(v.used for v in graphs),
            gib=torch.cuda.max_memory_allocated() / 2**30,
        )
        pick.base.clear()
        pick.wanted.clear()
        pick.count = pick.matched = 0
        rows = self.call("gradient", meta)
        data = self.mem[-1, :n].cuda()
        pos = 0
        for p in params:
            p.grad = data[pos : pos + p.numel()].view_as(p)
            pos += p.numel()
        assert pos == n
        if self.i != 0:
            return {}
        assert len(rows) == self.p
        raw, z = [
            np.asarray([r[k] for r in rows], dtype=np.int8).reshape(64)
            for k in ("native", "requests")
        ]
        assert (
            np.all((z >= 0) & (z < 8))
            if pick.name in ("D0", "FullR")
            else np.all(z == -1)
        )
        assert pick.name == "FullR" or np.array_equal(raw, z)
        summary = dict(
            zip(pilot.COLUMNS, np.mean([r["stats"] for r in rows], axis=0).tolist())
        )
        for k in ("paired", "fallback", "graph", "direct_checks"):
            summary[k] = sum(r[k] for r in rows)
        summary.update(
            wait=max(r["wait"] for r in rows),
            gib=max(r["gib"] for r in rows),
            native=digest(raw),
            requests=digest(z),
            switches=int((raw != z).sum()),
            histogram=np.bincount(z[z >= 0], minlength=8).tolist(),
        )
        return summary


def weights(params):
    h = hashlib.sha256()
    for p in params:
        h.update(p.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


class BlockPipeline(pilot.Pipeline):
    def __init__(self, reader, rows, args):
        super().__init__(reader, rows)
        self.width = 64 // args.size
        self.end = ((args.rank + 1) * self.width) % 64
        self.limit = args.stop * 64

    def start(self, i):
        if i % 64 == self.end:
            i += 64 - self.width
        if i < self.limit:
            super().start(i)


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
    pipe = BlockPipeline(reader, rows, args)
    first = args.rank == 0
    chunk = 64 // args.size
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
            size=args.size,
            driver=hash_file(Path(__file__).with_name("local_group.py")),
            reference=hash_file(Path(__file__).with_name("post_train.py")),
        )
        cfg = path / "config.json"
        checkpoint = path / "rolling.pt"
        if cfg.exists():
            assert json.loads(cfg.read_bytes()) == config
        elif first:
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
            if first:
                pilot.atom(path / f"metrics{done:04}.json", record["metric"])
            del record
        team = LocalTeam(args, params, config, done)
        if first:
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
                begin = args.rank * chunk
                pick.observed = (step - 1) * 64 + begin
                for j in range(begin, begin + chunk, 4):
                    values, delay = pilot.train_four(
                        a, pipe, (step - 1) * 64 + j, args.stop * 64
                    )
                    logs.append(values)
                    wait += delay
                stats = torch.stack(logs).mean(0)
                assert torch.isfinite(stats).all()
                reduce_start = time.monotonic()
                report = team.reduce(pick, stats, step, wait, pipe, graphs)
                torch.cuda.synchronize()
                reduction = time.monotonic() - reduce_start
                gn = torch.nn.utils.clip_grad_norm_(
                    params, 1.0, foreach=False, error_if_nonfinite=True
                )
                opt.step()
                torch.cuda.synchronize()
                retain = step in CHECKS or (args.mode != "formal" and step == args.stop)
                save = step % 32 == 0 or step == args.stop or retain
                if save:
                    assert pilot.fingerprint(a) == frozen
                    report["synchronized"] = weights(params)
                    team.call("snapshot", [step, report["synchronized"], frozen])
                if not first:
                    continue
                if not hasattr(h, "route"):
                    report.pop("M")
                    report.pop("positive_M")
                report["reduction"] = reduction
                report.update(
                    step=step,
                    grad=float(gn),
                    epoch=math.ceil(step / EPOCH_STEPS),
                    seconds=time.monotonic() - before,
                    elapsed=old_seconds + time.monotonic() - t0,
                    wall=time.time(),
                    arm=args.arm,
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
                if save:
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
        team.call("finish", [args.stop])
        team.conn.close()
        if first and args.stop == limit:
            pilot.atom(
                path / "complete.json",
                dict(
                    final=hash_file(path / f"step{limit}.ckpt"),
                    frozen=frozen,
                    optimizer=hash_file(checkpoint),
                    step=limit,
                ),
            )
        if first:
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
    for name in ("rank", "size", "fd"):
        p.add_argument("--" + name, type=int, required=True)
    p.add_argument("--buf", type=Path, required=True)
    train(p.parse_args())

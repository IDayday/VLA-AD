"""Train the same composed planner that is evaluated. The reference is always frozen."""

import sys
from pathlib import Path
from pending15 import ParallelPipeline, DeferredJoint
from replay15 import Capture, enabled
from nav_pipeline15 import stream_eval
from paired import *
from spec import schedule, SEED
from contextlib import nullcontext
from torch.nn.parallel import DistributedDataParallel as DDP
import time, datetime

FIELDS = "grpo policy bc_loss kl mean best valid eligible eligible_best evals preference pairs local_loss rate turn".split()


def persist(path, record):
    tmp = path.with_suffix(".partial")
    torch.save(record, tmp)
    tmp.replace(path)


def snapshot(m, head, step, cfg):
    actor = {
        k: v.detach().cpu()
        for k, v in m.state_dict().items()
        if not k.startswith("old_policy.")
    }
    assert len(actor) == 347 and int(head.count) == step * 64
    return dict(
        actor=actor,
        local={k: v.detach().cpu() for k, v in head.state_dict().items()},
        step=step,
        cfg=cfg,
    )


def restore(path, m, head, opt, cfg):
    state = c.retry(lambda: torch.load(path, map_location="cpu", weights_only=True))
    assert state["cfg"] == cfg
    missing, extra = m.load_state_dict(state["actor"], strict=False)
    assert (
        not extra
        and len(missing) == 347
        and all(k.startswith("old_policy.") for k in missing)
    )
    head.load_state_dict(state["local"])
    opt.load_state_dict(state["optimizer"])
    n = state["step"]
    assert n * 64 == int(head.count) and 0 < n <= cfg["stops"][-1]
    assert len(opt.state) == sum(len(g["params"]) for g in opt.param_groups)
    assert all(float(v["step"]) == n for v in opt.state.values())
    return n


def update_microbatches(learner, pipe, requests, bc):
    items = iter(pipe.iterate(requests))
    stats = []
    features = []
    for i in (0, 2):
        batch = [next(items), next(items)]
        seeds = [seed for row, seed in requests[i : i + 2]]
        with (
            learner.no_sync()
            if i == 0 and hasattr(learner, "no_sync")
            else nullcontext()
        ):
            loss, v = learner(batch, seeds, bc)
            assert (
                v.shape == (2, 15) and torch.isfinite(v).all() and torch.isfinite(loss)
            )
            (loss * 0.5).backward()
        stats.extend(v.unbind())
        features.extend(o["x"] for o in batch)
    return stats, features


def run(rank, dev, tag):
    root = D / "runs" / tag
    dest = root / "resume.pt"
    cfg = load(root / "experiment.json")
    assert cfg == load(D / (tag + "-lock.json")) and cfg["pair_weight"] == 0.01
    rows = load(R / "meta/train103.json")
    assert len(rows) == t.N == 103288
    torch.manual_seed(SEED)
    m = create(tag, dev)
    head = Local().to(dev)
    ref = m.old_policy.feature_encoder.weight.detach().clone()
    main = [p for p in m.parameters() if p.requires_grad]
    local = list(head.parameters())
    assert len(main) == 326
    opt = torch.optim.AdamW(
        [
            dict(params=main, lr=0.0001, weight_decay=0.0001),
            dict(params=local, lr=cfg["local_lr"], weight_decay=0.01),
        ],
        betas=(0.9, 0.95),
        foreach=False,
    )
    start = restore(dest, m, head, opt, cfg) if dest.exists() else 0
    learner = DDP(
        DeferredJoint(m, head),
        device_ids=[rank],
        broadcast_buffers=False,
        gradient_as_bucket_view=True,
    )

    def flag(cond):
        x = torch.tensor([int(cond)], device=dev)
        dist.broadcast(x, src=0)
        return bool(x.item())

    assert not flag(start < 0)
    if not rank:
        print(
            "JOINT",
            tag,
            "on",
            cfg["node"],
            "from",
            start,
            "batch",
            64,
            "stops",
            cfg["stops"],
            flush=True,
        )

    def test(step):
        slot = root / f"step-{step:05d}"
        if not flag(not rank and not (slot / "metrics.json").exists()):
            return
        if not rank:
            slot.mkdir(exist_ok=True)
            c.retry(lambda: persist(slot / "model.pt", snapshot(m, head, step, cfg)))
            c.write(root / "phase.json", dict(phase="navtest", step=step))
        dist.barrier()
        stream_eval(m, head, dev, rank, slot, pipe)
        dist.barrier()
        if not rank:
            aggregate(root, step)
        dist.barrier()

    assert start > cfg["warmup"]
    pipe = ParallelPipeline(m, head, dev)
    captures = [Capture(m.model), Capture(m.old_policy.model)]
    if start in cfg["stops"]:
        test(start)
    begin = time.monotonic()
    epoch = -1
    last_t = begin
    for step in range(start + 1, cfg["stops"][-1] + 1):
        ep, offset, scale = schedule(tag, step)
        if ep != epoch:
            epoch = ep
            ids = t.schedule(epoch)
            lr, bc = t.recipe(epoch)
            lr *= scale
            opt.param_groups[0]["lr"] = lr
        stats = []
        features = []
        opt.zero_grad(set_to_none=True)
        coupled = step > cfg["warmup"]
        assert coupled
        requests = [
            (rows[int(index)], SEED + 64 * (step - 1) + 16 * j + rank)
            for j, index in enumerate(ids[offset, :, rank])
        ]
        with enabled(m, captures):
            stats, features = update_microbatches(learner, pipe, requests, bc)
        assert (
            pipe.stats["received"] == 4
            and abs(pipe.stats["wait12"] + pipe.stats["wait34"] - pipe.stats["wait"])
            < 1.0e-7
        )
        assert len(captures[0].graphs) >= 2 and len(captures[1].graphs) >= 1
        norm = lambda pars: float(
            torch.nn.utils.clip_grad_norm_(
                pars, 1.0, foreach=False, error_if_nonfinite=True
            )
        )
        g1 = norm(main)
        g2 = norm(local)
        assert (
            g1 > 0
            and g2 > 0
            and not any(p.grad is not None for p in m.old_policy.parameters())
        )
        opt.step()
        head.observe(torch.cat(features, 0))
        assert int(head.count) == 64 * step
        v = torch.stack(stats).mean(0)
        dist.all_reduce(v)
        v /= 16
        # Timings are CPU wall time. Worker time overlaps GPU work.
        perf = torch.tensor(list(pipe.stats.values()), dtype=torch.float32, device=dev)
        dist.all_reduce(perf)
        pause = flag(not rank and (root / "PAUSE").exists())
        saving = step in cfg["stops"] or step in (1, 5) or step % 32 == 0 or pause
        if not rank:
            rec = dict(
                step=step,
                start=start,
                tag=tag,
                epoch=epoch,
                lr=lr,
                bc=bc,
                grad=g1,
                local_grad=g2,
                coupled=coupled,
                seconds=round(time.monotonic() - begin, 2),
                **dict(zip(FIELDS, v.tolist())),
            )
            now = time.monotonic()
            rec.update(
                engine="deferred2",
                captures=[len(g.graphs) for g in captures],
                duration=now - last_t,
                pipeline=dict(zip(pipe.stats, (perf / 16).tolist())),
            )
            last_t = now
            assert rec["evals"] == 60 and 0 <= rec["pairs"] <= 4
            if step == 1 and tag == "e170":
                assert abs(rec["kl"]) < 0.0001
            if saving:
                assert torch.equal(ref, m.old_policy.feature_encoder.weight)
                state = snapshot(m, head, step, cfg)
                c.retry(
                    lambda: persist(dest, dict(**state, optimizer=opt.state_dict()))
                )
                del state
            if step == start + 1 or step - 1 in cfg["stops"]:
                c.write(root / "phase.json", dict(phase="train", step=step))
            print(json.dumps(rec, allow_nan=False), flush=True)
            with (root / "updates.jsonl").open("a") as f:
                f.write(json.dumps(rec, allow_nan=False) + "\n")
            c.retry(lambda: c.write(root / "progress.json", rec))
        if saving:
            dist.barrier()
        if pause:
            if not rank:
                c.write(root / "phase.json", dict(phase="paused", step=step))
            pipe.close()
            return
        if step in cfg["stops"]:
            test(step)
            last_t = time.monotonic()
    pipe.close()
    if not rank:
        history = load(root / "history.json")
        assert [r["step"] for r in history] == cfg["stops"]
        c.write(
            root / "complete.json",
            dict(status="COMPLETE", latest=history[-1], best=load(root / "best.json")),
        )
        c.write(root / "phase.json", dict(phase="complete", step=history[-1]["step"]))

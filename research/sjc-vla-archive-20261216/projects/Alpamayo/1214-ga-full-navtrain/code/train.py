"""Single-node DDP trainer with online candidate labels and resumable epochs."""
import argparse
from collections import deque
import hashlib
from itertools import zip_longest
import json
from concurrent.futures import ProcessPoolExecutor
import math
import multiprocessing as mp
import os
from pathlib import Path
import random
import socket
import sys
import time

import numpy as np
import torch
import torch.distributed as dist
from torch.nn import functional as F
from torch.utils.data import DataLoader, DistributedSampler

from assets import BATCH_SIZE, GROUPS, ROOT, SPLITS, TRAIN_EPOCHS, TRAIN_SCENES, TRAIN_SEED, V2_GROUPS, read, sha, write
from data import Scenes, to_device
from labels import score_scene
from model import Planner, V1, V2

sys.path.insert(0, str(ROOT.parent.parent / "compute-pool"))
from poollib.monitor import progress


def init_rank():
    size = int(os.environ.get("WORLD_SIZE", 1))
    rank = int(os.environ.get("LOCAL_RANK", 0))
    if size not in (1, 16) or int(os.environ.get("LOCAL_WORLD_SIZE", 1)) != size:
        raise RuntimeError("Only one single-card or single-node 16-card job is supported")
    torch.cuda.set_device(rank)
    if size > 1:
        dist.init_process_group("nccl")
    return size, rank, torch.device("cuda", rank)


def state_dict(model):
    return {name: value.detach().cpu() for name, value in model.named_parameters() if value.requires_grad}


def load_state(model, state):
    params = {name: value for name, value in model.named_parameters() if value.requires_grad}
    assert params.keys() == state.keys()
    with torch.no_grad():
        for name, param in params.items():
            param.copy_(state[name])


def rng_state():
    return dict(torch=torch.get_rng_state(), cuda=torch.cuda.get_rng_state(),
                python=random.getstate(), numpy=np.random.get_state())


def restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    torch.cuda.set_rng_state(state["cuda"])


def save_model(path, planner, optimizer, scheduler, epoch, step, size, rank, binding, coverage):
    if rank == 0:
        path.mkdir(parents=True, exist_ok=True)
        tmp = path / "state.tmp"
        torch.save(dict(group=planner.group, model=state_dict(planner), optimizer=optimizer.state_dict(),
                        scheduler=scheduler.state_dict(), epoch=epoch, step=step, world_size=size,
                        binding=binding), tmp)
        tmp.replace(path / "state.pt")
    if size > 1:
        dist.barrier()
    tmp = path / f"rng-{rank}.tmp"
    torch.save(rng_state(), tmp)
    tmp.replace(path / f"rng-{rank}.pt")
    if size > 1:
        dist.barrier()
    if rank == 0:
        write(path / "accepted.json", dict(status="PASS", group=planner.group, epoch=epoch,
              step=step, world_size=size, state_sha256=sha(path / "state.pt"),
              binding=binding, coverage=coverage))


def verify_gradients(planner, proposals, scores, target, group):
    trainable = [(key, param) for key, param in planner.named_parameters() if param.requires_grad]
    names, params = zip(*trainable, strict=True)
    results = {}
    losses = {"generator": (proposals.float() - target[:, None]).abs().sum(-1).mean(-1).min(-1).values.mean()}
    losses.update({key: value.float().square().mean() for key, value in scores.items()})
    for part, loss in losses.items():
        gradients = torch.autograd.grad(loss, params, allow_unused=True, retain_graph=True)
        reached = {name for name, gradient in zip(names, gradients, strict=True) if gradient is not None}
        lo = any(name.startswith("edge.") for name in reached)
        if part == "generator":
            assert lo and "queries.weight" in reached and not any(x.startswith("scorers.") for x in reached)
        else:
            assert "queries.weight" not in reached and lo == (group != "g34")
            assert any(name.startswith(f"scorers.{part}.") for name in reached)
            if group == "g34":
                assert "generator_ego.weight" not in reached and ("registers" in reached) == (part == "g4")
        results[part] = dict(reaches_language_lora=lo, parameters=len(reached))
    return results


def synchronize_gradients(params, size):
    # Several microbatches may have outstanding simulation futures. Reduce their
    # accumulated gradients once after all local backwards, as DDP accumulation does.
    if size == 1:
        return
    buckets = torch.cat([param.grad.reshape(-1) for param in params])
    dist.all_reduce(buckets)
    buckets.div_(size)
    for param, gradient in zip(params, buckets.split([param.numel() for param in params]), strict=True):
        param.grad.copy_(gradient.view_as(param))


def train(args):
    size, rank, device = init_rank()
    if args.verify and size != 1:
        raise ValueError("Run per-loss gradient audit in DSW")
    torch.set_num_threads(1)
    torch.manual_seed(TRAIN_SEED)
    np.random.seed(TRAIN_SEED)
    random.seed(TRAIN_SEED)
    planner = Planner(args.group).to(device)
    matrix = {k: p for k, p in planner.named_parameters() if p.requires_grad}
    lora = [p for k, p in matrix.items() if k.startswith("edge.")]
    heads = [p for k, p in matrix.items() if not k.startswith("edge.")]
    optimizer = torch.optim.AdamW([dict(params=lora, lr=5e-5), dict(params=heads, lr=2e-4)], weight_decay=.01)
    if size > 1:
        with torch.no_grad():
            parameters = tuple(matrix.values())
            packed = torch.cat([param.reshape(-1) for param in parameters])
            dist.broadcast(packed, src=0)
            for param, value in zip(parameters, packed.split([param.numel() for param in parameters]), strict=True):
                param.copy_(value.view_as(param))
            del packed, value
    prepared = read(ROOT / "records/data-prepared.json")
    manifest = sha(SPLITS["TRAIN"])
    assert prepared["rows"] == TRAIN_SCENES and prepared["manifest_sha256"] == manifest
    prepared_token_sha = prepared["official_token_sha256"]
    if not args.smoke:
        proof = read(ROOT / "records/data-accepted.json")
        assert (proof["status"], proof["manifest_sha256"]) == ("PASS", manifest)
        assert size == 16 and args.epochs == TRAIN_EPOCHS and args.steps == 0
    binding = dict(manifest_sha256=manifest, scenes=TRAIN_SCENES, seed=TRAIN_SEED,
                   batch_size=BATCH_SIZE, epochs=args.epochs, smoke=args.smoke)
    dataset = Scenes(planner.edge.config, "TRAIN", args.smoke)
    if not args.smoke:
        assert len(dataset) == TRAIN_SCENES
    sampler = DistributedSampler(dataset, num_replicas=size, rank=rank, seed=TRAIN_SEED)
    loader_options = dict(batch_size=1, sampler=sampler, collate_fn=dataset.collate,
                          num_workers=args.workers, pin_memory=True)
    if args.workers:
        loader_options.update(multiprocessing_context="fork", persistent_workers=True, prefetch_factor=1)
    loader = DataLoader(dataset, **loader_options)
    accum = BATCH_SIZE // size if size > 1 or not args.smoke else args.local_accum
    depth = min(accum, args.inflight)
    if depth < 1 or args.score_workers < 1:
        raise ValueError("Positive pipeline depth and worker count required")
    # Keep the smoke on the exact accumulation path without spending its early steps at zero LR.
    total = math.ceil(len(loader) / accum) * args.epochs
    total = total if not args.smoke else math.ceil(TRAIN_SCENES / BATCH_SIZE) * TRAIN_EPOCHS
    warmup = max(1, int(total * 0.1))

    def scale(step):
        if step < warmup:
            return (step+1)/warmup
        return (1 + math.cos(math.pi * min(1, (step-warmup)/(total-warmup)))) / 2

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, scale)
    start_epoch = 1
    global_step = 0
    started = time.monotonic()
    if args.resume:
        saved = torch.load(args.resume / "state.pt", weights_only=False, map_location="cpu")
        assert saved["group"] == args.group and saved["world_size"] == size and saved["binding"] == binding
        load_state(planner, saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        start_epoch, global_step = saved["epoch"]+1, saved["step"]
        restore_rng(torch.load(args.resume / f"rng-{rank}.pt", weights_only=False, map_location="cpu"))
    else:
        torch.manual_seed(TRAIN_SEED + rank)
    if rank == 0:
        args.output.mkdir(parents=True, exist_ok=True)
        initial_common = {}
        if not args.resume:
            for name, param in matrix.items():
                value = param.detach().cpu().contiguous().view(torch.uint8).numpy()
                initial_common[name] = hashlib.sha256(value.tobytes()).hexdigest()
            write(args.output / "initialization.json", dict(binding=binding, weights=initial_common))
        print(dict(group=args.group, rank=rank, ranks=size, accumulation=accum,
                   total_updates=total, samples=len(dataset), node=socket.gethostname(),
                   score_workers_per_rank=args.score_workers, inflight_per_rank=depth), flush=True)
    durations = []
    grad_receipt = {}
    metric_names = V2 if args.group in V2_GROUPS else V1
    with ProcessPoolExecutor(max_workers=args.score_workers, mp_context=mp.get_context("spawn")) as score_pool:
        for epoch in range(start_epoch, args.epochs+1):
            sampler.set_epoch(epoch-1)
            maximum = min(len(loader), args.steps*accum) if args.steps else len(loader)
            iterator = iter(loader)
            positions = list(sampler)
            consumed = []
            for first in range(0, maximum, accum):
                prepared = deque()
                timings = np.zeros(4)
                step_started = time.monotonic()
                count = min(accum, maximum-first)
                valid_count = min(size * count, len(dataset) - size * first)
                assert valid_count > 0
                step_losses = torch.zeros(2, device=device)
                for position in range(count+depth-1):
                    if position < count:
                        index = first + position
                        tick = time.monotonic()
                        batch = to_device(next(iterator), device)
                        token = batch["tokens"][0]
                        expected_token = dataset.rows[positions[index]][0]
                        assert token == expected_token, (token, expected_token, rank, index)
                        valid_sample = index * size + rank < len(dataset)
                        if valid_sample:
                            consumed.append(token)
                        timings[0] += time.monotonic()-tick
                        tick = time.monotonic()
                        audit = args.verify and global_step == 0 and position == 0
                        if audit:
                            before_forward = torch.cuda.get_rng_state()
                        with torch.autocast("cuda", dtype=torch.bfloat16):
                            proposals, scores = planner(batch)
                        candidates = proposals.detach().float().cpu().numpy()
                        if not np.isfinite(candidates).all():
                            raise RuntimeError("Nonfinite candidates")
                        pending = score_pool.submit(score_scene, args.group, batch["tokens"][0],
                                                    batch["logs"][0], candidates[0], audit)
                        timings[1] += time.monotonic()-tick
                        target = batch["target"]
                        generation = (proposals.float()-target[:, None]).abs().sum(-1).mean(-1).min(-1).values.mean()
                        if audit:
                            grad_receipt = verify_gradients(planner, proposals, scores, target, args.group)
                            if args.group == "g34":
                                after_forward = torch.cuda.get_rng_state()
                                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                                    torch.cuda.set_rng_state(before_forward)
                                    isolated, _ = planner(batch, use_registers=False)
                                torch.cuda.set_rng_state(after_forward)
                                torch.testing.assert_close(proposals.detach(), isolated, atol=0, rtol=0)
                        prepared.append((pending, generation, scores, valid_sample))
                    if position < depth-1:
                        continue
                    pending, generation, scores, valid_sample = prepared.popleft()
                    tick = time.monotonic()
                    target_score = torch.as_tensor(pending.result(), device=device)[None]
                    timings[2] += time.monotonic()-tick
                    tick = time.monotonic()
                    total_loss = generation
                    for logits in scores.values():
                        valid = target_score <= 1
                        per_component = F.binary_cross_entropy_with_logits(
                            logits.float(), target_score.clamp(0, 1), reduction="none")
                        component = (per_component * valid).sum((0, 1)) / valid.sum((0, 1)).clamp(min=1)
                        total_loss = total_loss + (6/len(metric_names))*component.sum()
                    weight = size / valid_count if valid_sample else 0.
                    (total_loss * weight).backward()
                    step_losses += torch.stack((total_loss.detach(), generation.detach())) * weight
                    timings[3] += time.monotonic()-tick
                if global_step == 0:
                    absent = [name for name, param in matrix.items() if param.grad is None]
                    if absent:
                        raise RuntimeError(f"Disconnected parameters: {absent}")
                synchronize_gradients(tuple(matrix.values()), size)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                torch.cuda.synchronize()
                global_step += 1
                durations.append(time.monotonic()-step_started)
                if rank == 0:
                    loss_value, gen_value = step_losses.tolist()
                    detail = dict(group=args.group, epoch=epoch, step=global_step, seconds=durations[-1],
                                  phases=dict(zip(("input","forward","online_wait","backward"), timings.tolist())),
                                  loss=loss_value, generation=gen_value,
                                  peak_gib=torch.cuda.max_memory_allocated()/2**30)
                    with (args.output/"steps.jsonl").open("a") as log:
                        log.write(json.dumps(detail, allow_nan=False)+"\n")
                    if args.smoke or global_step%25 == 0:
                        print(detail, flush=True)
                        if os.environ.get("COMPUTE_POOL_RUN_DIR"):
                            progress(global_step, total, "training steps")
            coverage = None
            if not args.smoke:
                all_tokens = [None] * size
                dist.all_gather_object(all_tokens, consumed)
                flattened = [token for column in all_tokens for token in column]
                assert len(flattened) == len(set(flattened)) == TRAIN_SCENES
                digest = hashlib.sha256(("\n".join(sorted(flattened)) + "\n").encode()).hexdigest()
                assert digest == prepared_token_sha
                ordered = (token for row in zip_longest(*all_tokens) for token in row if token is not None)
                order_digest = hashlib.sha256("\n".join(ordered).encode()).hexdigest()
                coverage = dict(count=len(flattened), token_sha256=digest, order_sha256=order_digest)
            save_model(args.output / f"epoch-{epoch:02d}", planner, optimizer, scheduler,
                       epoch, global_step, size, rank, binding, coverage)
            if args.smoke:
                if args.verify:
                    saved = torch.load(args.output/f"epoch-{epoch:02d}/state.pt",
                                       map_location="cpu", weights_only=False)
                    load_state(planner, saved["model"])
                if rank == 0:
                    usable = durations[3:] if len(durations) > 3 else durations[1:]
                    write(args.output/"accepted.json", dict(
                        status="PASS", rank_count=size, step_count=global_step, node=socket.gethostname(),
                        group=args.group, warm_step_seconds=usable, mean_seconds=float(np.mean(usable)),
                        inflight=depth, scorer_processes=size*min(args.score_workers, depth),
                        full_epoch_steps=math.ceil(TRAIN_SCENES/BATCH_SIZE), elapsed=time.monotonic()-started,
                        peak_gib=torch.cuda.max_memory_allocated()/2**30, gradient_audit=grad_receipt))
                    if os.environ.get("COMPUTE_POOL_RUN_DIR"):
                        progress(global_step, global_step, "smoke completed")
                break
    if rank == 0 and not args.smoke and os.environ.get("COMPUTE_POOL_RUN_DIR"):
        progress(global_step, total, "training steps")
    if size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("group", choices=GROUPS)
    parser.add_argument("output", type=Path)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--steps", type=int, default=0)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--score-workers", type=int, default=4)
    parser.add_argument("--inflight", type=int, default=4)
    parser.add_argument("--local-accum", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--verify", action="store_true")
    train(parser.parse_args())

"""Persistent trainer that reduces one local mini-batch per global optimizer step."""

import datetime
import hashlib
import itertools
import json
import os
from pathlib import Path
import sys
import time


directory = Path(sys.argv[1])
settings = json.loads((directory / "settings.json").read_text())
sys.path.insert(0, settings["release"])
if settings.get('trainer_cpu_affinity'):
    os.sched_setaffinity(0, settings['trainer_cpu_affinity'][int(os.environ['LOCAL_RANK'])])

import torch
import torch.distributed as dist
from safetensors.torch import save_file

from driver import frozen_signature, save_json, signature
from owner import alive
from policies import cached_vlm_replay, load_full, restore_cache, sde_step, velocity, vlm_replay
from update import buckets, compute_ppo_surrogate, offload_saved_activations
from expert_batch import expert_batch_logratio


def expert_logprobs(expert, record):
    """Recover diagonal-Gaussian joint ratios from the historical mean log densities."""
    cache = restore_cache(record["pairs"])
    pos, mask = record["pos"].cuda(), record["mask"].cuda()
    estimates = []
    behavior = []
    for i, (x, nxt, log_density) in enumerate(record["rows"]):
        x = x.cuda()
        t = record["times"][i]
        vel = velocity(expert, x, x.new_full((x.shape[0], 1, 1), t), cache, pos, mask, record["prefix"])
        _, lp, _, _ = sde_step(vel, t, record["times"], x, 0.2, next_sample=nxt.cuda())
        estimates.append(lp.float())
        behavior.append(log_density.cuda().float())
    sampled = torch.stack(behavior)
    if not torch.allclose(sampled.mean(0), record["old"].cuda(), atol=1e-6, rtol=1e-6):
        raise ValueError("Saved expert transition densities disagree with the driver")
    return torch.stack(estimates), sampled, x[0].numel()


def policy_logratio(module, record, same_version):
    """Recompute the likelihood in the same space used by the behavior policy."""
    if settings["scope"] == "expert":
        new, old, width = expert_logprobs(module, record)
        delta = new - old
        # Initial diffusion noise is sampled independently of the policy and cancels.
        return delta.sum(0) * width, delta.detach().abs().max()
    old = record["old"].cuda().float()
    if record["action_at"] <= 128:
        lp = vlm_replay(module, record)
        if not same_version or (lp.detach() - old).abs().max().item() <= .35:
            delta = lp.float() - old
            return delta, delta.detach().abs().max()
        del lp
    with offload_saved_activations(module):
        lp = cached_vlm_replay(module, record)
    delta = lp.float() - old
    return delta, delta.detach().abs().max()


class Trainer:
    def __init__(self):
        self.rank = int(os.environ["RANK"])
        self.local_rank = int(os.environ["LOCAL_RANK"])
        self.world = int(os.environ["WORLD_SIZE"])
        self.local_world = int(os.environ["LOCAL_WORLD_SIZE"])
        self.version = 0
        torch.cuda.set_device(self.local_rank)
        dist.init_process_group("nccl", timeout=datetime.timedelta(minutes=12))
        self.model = load_full(settings["model"])
        self.model.requires_grad_(False)
        self.module = self.model.expert if settings["scope"] == "expert" else self.model.vlm
        self.module.requires_grad_(True)
        if settings["model"] == "1.5":
            from transformers.modeling_layers import GradientCheckpointingLayer

            self.module.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            for layer in self.module.modules():
                if isinstance(layer, GradientCheckpointingLayer):
                    layer.training = True
        self.named = list(self.module.named_parameters())
        self.frozen = frozen_signature(self.model, self.module)
        self.signature = signature(self.module)
        self.agree()
        self.sharded = settings["scope"] == "vlm"
        self.owners = {}
        load = [0] * self.world
        for name, param in sorted(self.named, key=lambda item: -item[1].numel()):
            owner = min(range(self.world), key=load.__getitem__)
            self.owners[name] = owner
            load[owner] += param.numel()
        self.trainable = [p for name, p in self.named if not self.sharded or self.owners[name] == self.rank]
        self.masters = [torch.nn.Parameter(p.detach().float().clone()) for p in self.trainable]
        self.optimizer = torch.optim.AdamW(self.masters, lr=settings["lr"], weight_decay=0, foreach=False)

    def agree(self):
        digest = hashlib.sha256(bytes.fromhex(self.signature) + bytes.fromhex(self.frozen)).digest()
        local = torch.tensor(list(digest), dtype=torch.uint8, device="cuda")
        announced = local.clone()
        dist.broadcast(announced, src=0)
        if not torch.equal(local, announced):
            raise RuntimeError("Training replicas have different parameter fingerprints")

    def step(self, batch):
        if batch["before"] != self.version:
            raise RuntimeError("Trainer and coordinator disagree about the current policy version")
        items = batch["rows"]
        start = time.monotonic()
        started_at = time.time()
        self.module.zero_grad(set_to_none=True)
        self.optimizer.zero_grad(set_to_none=True)
        metrics = torch.zeros(6, dtype=torch.float64, device="cuda")
        diagnostics = torch.zeros(2, device="cuda")
        local_max_lag = 0
        replay_load_seconds = 0.
        profile = settings.get("profile_trainer", False)
        width = settings["expert_forward_batch"] if settings["scope"] == "expert" else 1
        for start_row in range(0, len(items), width):
            chunk = items[start_row:start_row + width]
            if profile:
                replay_started = time.monotonic()
            replays, lags = zip(*(self.load_entry(entry) for entry in chunk))
            if profile:
                replay_load_seconds += time.monotonic() - replay_started
            with torch.autocast("cuda", dtype=torch.bfloat16):
                if len(chunk) == 1:
                    delta, errors = policy_logratio(self.module, replays[0], lags[0] == 0)
                    errors = errors.reshape(1)
                else:
                    delta, errors = expert_batch_logratio(
                        self.module, replays, direct_pack=settings.get("pack_expert_replay", False),
                        pinned=settings.get("pin_expert_replay", False),
                    )
            if not torch.isfinite(delta).all().item():
                raise ValueError("Replay produced a non-finite likelihood ratio")
            for i, lag in enumerate(lags):
                if lag == 0:
                    diagnostics[0] = torch.maximum(diagnostics[0], errors[i])
            local_max_lag = max(local_max_lag, max(lags))
            advantages = torch.tensor([row["advantage"] for row in chunk], device="cuda",
                                      dtype=delta.dtype).expand_as(delta)
            loss, ratios = compute_ppo_surrogate(
                delta, torch.zeros_like(delta), advantages,
                .2, .2, torch.zeros_like(delta, dtype=torch.bool),
            )
            (loss * len(chunk)).backward()
            ratios = ratios.detach()
            metrics += torch.stack([
                loss.detach().new_tensor(len(chunk)), loss.detach().new_tensor(sum(lags)),
                loss.detach() * len(chunk), ratios.mean() * len(chunk), ratios.square().mean() * len(chunk),
                ((ratios - 1).abs() > .2).float().mean() * len(chunk),
            ]).double()
        compute_seconds = time.monotonic() - start
        diagnostics[1] = local_max_lag
        dist.all_reduce(metrics)
        dist.all_reduce(diagnostics, op=dist.ReduceOp.MAX)
        count = int(metrics[0].item())
        if not count:
            return {"empty": True, "version": self.version}
        error, max_lag = diagnostics.tolist()
        if error > (.045 if settings["scope"] == "expert" else .40):
            raise ValueError(f"Same-version probability replay drift {error:.5g}")
        sync_start = time.monotonic()
        for part in buckets(self.named):
            grads = [p.grad if p.grad is not None else torch.zeros_like(p) for _, p in part]
            flat = torch.cat([g.flatten().float() for g in grads])
            dist.all_reduce(flat)
            flat.div_(count)
            for (_, p), grad in zip(part, flat.split([g.numel() for g in grads]), strict=True):
                p.grad = grad.reshape(p.shape).to(p.dtype)
        norm = torch.nn.utils.clip_grad_norm_(self.module.parameters(), 1., error_if_nonfinite=True).item()
        grads_done = time.monotonic()
        for master, p in zip(self.masters, self.trainable, strict=True):
            master.grad = p.grad.float()
        self.optimizer.step()
        with torch.no_grad():
            for master, p in zip(self.masters, self.trainable, strict=True):
                p.copy_(master)
            if self.sharded:
                for rank in range(self.world):
                    for part in buckets([(n, p) for n, p in self.named if self.owners[n] == rank]):
                        params = [p for _, p in part]
                        flat = torch.cat([p.flatten() for p in params])
                        dist.broadcast(flat, src=rank)
                        for p, view in zip(params, flat.split([p.numel() for p in params]), strict=True):
                            p.copy_(view.reshape(p.shape))
        optimizer_done = time.monotonic()
        self.version += 1
        self.signature = signature(self.module)
        self.agree()
        verified = time.monotonic()
        policy = None
        if self.local_rank == 0 and self.version % settings["publish_every"] == 0:
            policy = self.publish(directory / f"policy-{self.version}.safetensors")
        dist.barrier()
        values = metrics.tolist()
        finished = time.monotonic()
        if profile:
            timing = dict(
                rank=self.rank, version=self.version, local_decisions=len(items), global_decisions=count,
                started_epoch=started_at, finished_epoch=time.time(), replay_load_seconds=replay_load_seconds,
                replay_and_backward_seconds=compute_seconds,
                ready_collective_seconds=sync_start - start - compute_seconds,
                reduce_and_clip_seconds=grads_done - sync_start,
                optimizer_seconds=optimizer_done - grads_done,
                fingerprint_seconds=verified - optimizer_done,
                publish_and_barrier_seconds=finished - verified,
            )
            with (directory / f"timing-{self.local_rank}.jsonl").open("a") as stream:
                stream.write(json.dumps(timing, allow_nan=False) + "\n")
        return dict(
            version=self.version, decisions=count, mean_lag=values[1] / count, loss=values[2] / count,
            mean_ratio=values[3] / count,
            effective_sample_fraction=values[3] ** 2 / (count * values[4]),
            outside_clip_fraction=values[5] / count, compute_seconds=compute_seconds,
            commit_seconds=finished-sync_start,
            gradient_norm=norm, signature=self.signature, same_version_max_error=error, max_lag=int(max_lag),
            first_rank_started_epoch=started_at, policy=policy,
        )

    def load_entry(self, entry):
        replay = torch.load(entry["path"], weights_only=True, map_location="cpu",
                            mmap=settings.get("mmap_replay", False))
        lag = self.version - entry["version"]
        if not 0 <= lag <= settings["max_lag"]:
            raise ValueError("Replay exceeded the configured policy window")
        if (replay["version"], replay["signature"], replay["scope"], replay["model"]) != (
            entry["version"], entry["signature"], settings["scope"], settings["model"]
        ):
            raise ValueError("Policy or replay identity mismatch")
        if lag == 0 and replay["signature"] != self.signature:
            raise ValueError("Same-version replay has a different fingerprint")
        return replay, lag

    def publish(self, weights):
        if frozen_signature(self.model, self.module) != self.frozen:
            raise RuntimeError("Frozen weights changed")
        temp = weights.with_suffix(".part")
        save_file({n: t.detach().cpu().contiguous() for n, t in self.module.state_dict().items()}, str(temp))
        temp.replace(weights)
        return dict(checkpoint=str(weights), version=self.version, signature=self.signature)

    def save(self):
        if self.local_rank == 0:
            self.publish(directory / "final.safetensors")
        torch.save({"masters": [p.detach().cpu() for p in self.masters],
                    "optimizer": self.optimizer.state_dict(), "version": self.version,
                    "signature": self.signature}, directory / f"optimizer-{self.rank}.pt")
        dist.barrier()
        if self.local_rank == 0:
            save_json(directory / "saved.json", {"version": self.version, "signature": self.signature})


def main():
    trainer = Trainer()
    try:
        if trainer.local_rank == 0:
            save_json(directory / "ready.json", {"signature": trainer.signature, "world": trainer.world})
        saved = False
        for i in itertools.count():
            cmd = directory / f"train-{i}-{trainer.local_rank}.json"
            while not cmd.exists():
                if (directory / "stop").exists() or not alive(settings["owner"]):
                    return
                if not saved and (directory / "save.json").exists():
                    trainer.save()
                    saved = True
                time.sleep(.05)
            result = trainer.step(json.loads(cmd.read_text()))
            if trainer.local_rank == 0:
                save_json(directory / f"done-{i}.json", result)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()

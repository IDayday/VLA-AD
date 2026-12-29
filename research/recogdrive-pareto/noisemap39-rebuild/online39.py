"""Distributed optimizer, genuine simulation and full-state persistence for RL."""
import json
import lzma
import os
from pathlib import Path
import pickle
import threading
from collections import Counter

import numpy as np
import torch

from review39 import atomic

_simulation = None


class Calls:
    """Thread-safe in-memory entries, including checkpoint recomputation."""
    def __init__(self):
        self.values = Counter()
        self.lock = threading.Lock()

    def add(self, **values):
        with self.lock:
            self.values.update(values)


class PersistentCompute:
    """Lifetime counts survive optimizer rollback; no scene identifiers exported."""
    def __init__(self, out, rank):
        self.path = out / "public/rl/compute" / f"rank-{rank:02d}.json"
        self.values = Counter(json.loads(self.path.read_text())["counts"] if self.path.exists() else {})

    def add(self, phase, calls=None, **values):
        if calls is not None:
            self.values.update({phase + "_" + key: value for key, value in calls.values.items()})
        self.values.update(values)
        atomic(self.path, dict(counter_scope="completed_recorded_calls_including_technical_replays",
                               counts=dict(self.values)))


def init_simulator(bank, metrics):
    global _simulation
    import tracking19
    tracking19.init()
    rows = json.loads((Path(bank) / "meta/train103.json").read_text())
    _simulation = tracking19, rows, Path(metrics)


def simulate(task):
    row_index, plans = task
    tr, rows, root = _simulation
    row = rows[row_index]
    path = root / row["log"] / "unknown" / row["token"] / "metric_cache.pkl"
    with lzma.open(path, "rb") as stream:
        cache = pickle.load(stream)
    values = tr.pdm_score_batch_same_cache(cache, plans, tr.sampling, tr.sim,
                                         tr.scorer, use_exact_array_conversion=False)
    return np.array([[v.score, v.no_at_fault_collisions, v.drivable_area_compliance,
                      v.ego_progress, v.time_to_collision_within_bound, v.comfort,
                      v.driving_direction_compliance] for v in values], np.float64)


def mean_gradients(parameters, scenes, bucket_size=16_000_000):
    """Manual data-parallel SUM/scenes for custom shared-prefix policy forwards.

    All ranks iterate the same trainable parameter list; absent gradients are
    explicit zeros. No custom forward bypasses an armed DDP reducer.
    """
    distributed = torch.distributed.is_initialized()
    pending, count = [], 0

    def flush():
        if not pending:
            return
        flat = torch.cat([parameter.grad.reshape(-1) for parameter in pending])
        if distributed:
            torch.distributed.all_reduce(flat)
        flat.div_(scenes)
        first = 0
        for parameter in pending:
            size = parameter.numel()
            parameter.grad.copy_(flat[first:first + size].reshape_as(parameter))
            first += size
        pending.clear()

    for parameter in parameters:
        if parameter.grad is None:
            parameter.grad = torch.zeros_like(parameter)
        if parameter.numel() >= bucket_size:
            flush()
            count = 0
            if distributed:
                torch.distributed.all_reduce(parameter.grad)
            parameter.grad.div_(scenes)
        else:
            if count + parameter.numel() > bucket_size:
                flush()
                count = 0
            pending.append(parameter)
            count += parameter.numel()
    flush()


def atomic_torch(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    torch.save(value, temporary)
    temporary.replace(path)


def save(model, optimizer, scheduler, out, state, rank, world, processor=None):
    folder = out / "private/rl" / f"checkpoint-{state['batch_step']:07d}"
    folder.mkdir(parents=True, exist_ok=True)
    atomic_torch(folder / f"rank-{rank:02d}-rng.pt", dict(
        cpu=torch.get_rng_state(), cuda=torch.cuda.get_rng_state(), numpy=np.random.get_state()))
    if rank == 0:
        model.save_pretrained(folder / "actor", safe_serialization=True)
        if processor is not None:
            processor.save_pretrained(folder / "actor")
        atomic_torch(folder / "optimizer.pt", optimizer.state_dict())
        atomic_torch(folder / "scheduler.pt", scheduler.state_dict())
        atomic(folder / "state.json", state)
    if world > 1:
        torch.distributed.barrier()
    if rank == 0:
        atomic(out / "private/rl-last-checkpoint.json", dict(checkpoint=str(folder), **state))
        atomic(out / "public/rl/checkpoints" / f"batch-{state['batch_step']:07d}.json",
               {key: value for key, value in state.items() if key != "source_checkpoint"})


def restore(folder, optimizer, scheduler, rank):
    optimizer.load_state_dict(torch.load(folder / "optimizer.pt", map_location="cpu", weights_only=False))
    scheduler.load_state_dict(torch.load(folder / "scheduler.pt", map_location="cpu", weights_only=False))
    rng = torch.load(folder / f"rank-{rank:02d}-rng.pt", map_location="cpu", weights_only=False)
    torch.set_rng_state(rng["cpu"])
    torch.cuda.set_rng_state(rng["cuda"])
    np.random.set_state(rng["numpy"])
    return json.loads((folder / "state.json").read_text())

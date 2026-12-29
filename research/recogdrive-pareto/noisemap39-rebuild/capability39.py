"""Formal checkpoint panel: callable intents under native ODE generation.

The panel is independent of optimization and never gates continuation. Physics
and map observations are measured without the request, then matched to it.
Unobserved lane-crossing permission remains unknown, not a successful maneuver.
"""
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
from pathlib import Path

import numpy as np
import torch
from alpamayo2edge_sft.processor import Alpamayo2EdgeCollator

from data39 import ObservationDataset
from eval39 import move
from online39 import init_simulator
import online39
from policy39 import prefill, velocity, decode
from review39 import atomic
from states39 import semantics


def match(request, longitudinal, topology, lane, turn):
    top, speed = divmod(request, 5)
    facts = []
    if top == 0:
        facts.append(1 if topology == 0 else 0 if topology in [3, 4] or lane in [-1, 1] else -1)
    elif top in [1, 2]:
        desired = 1 if top == 1 else -1
        facts.append(0 if lane in [0, -desired] else -1)
    elif top in [3, 4]:
        desired = 1 if top == 3 else -1
        facts.append(1 if turn == desired else 0 if turn in [0, -desired] else -1)
    if speed < 4:
        facts.append(int(longitudinal[speed]))
    if not facts:
        return -1  # auto/auto is not evidence of following an explicit request
    return 0 if 0 in facts else -1 if -1 in facts else 1


def measure(task):
    number, plans = task
    import lzma
    import pickle
    import semantic
    tr, rows, root = online39._simulation
    row = rows[number]
    with lzma.open(root / row["log"] / "unknown" / row["token"] / "metric_cache.pkl", "rb") as stream:
        cache = pickle.load(stream)
    results = tr.pdm_score_batch_same_cache(cache, plans, tr.sampling, tr.sim, tr.scorer,
                                           use_exact_array_conversion=False)
    scores, quality, matched = [], [], []
    for index, (result, world) in enumerate(zip(results, tr.sim.latest[1:])):
        longitudinal, topology, lane, turn, _, _ = semantics(cache, world, semantic)
        success = match(index // 2, longitudinal, topology, lane, turn)
        physical = all(value >= 1 - 1e-7 for value in (
            result.no_at_fault_collisions, result.drivable_area_compliance,
            result.time_to_collision_within_bound, result.comfort, result.driving_direction_compliance))
        scores.append(result.score)
        quality.append(physical)
        matched.append(success)
    scores = np.asarray(scores).reshape(30, 2)
    physical = np.asarray(quality).reshape(30, 2)
    measured = np.asarray(matched).reshape(30, 2)
    return dict(known=(measured >= 0).sum(1).tolist(), unknown=(measured < 0).sum(1).tolist(),
                hit=(measured == 1).sum(1).tolist(), physical=physical.sum(1).tolist(),
                hit_and_physical=((measured == 1) & physical).sum(1).tolist(),
                stable=((measured == 1) & physical).all(1).astype(int).tolist(),
                pdms_sum=scores.sum(1).tolist())


def panel(dataset):
    """Round-robin official validation logs; fixed independently of scores."""
    buckets = {}
    for index, row in enumerate(dataset.rows):
        buckets.setdefault(Path(row["raw_path"]).stem, []).append(index)
    rng = np.random.default_rng(390802)
    logs = list(buckets)
    rng.shuffle(logs)
    for log in logs:
        rng.shuffle(buckets[log])
    chosen, offset = [], 0
    while len(chosen) < min(512, len(dataset)):
        for log in logs:
            if offset < len(buckets[log]):
                chosen.append(buckets[log][offset])
                if len(chosen) == min(512, len(dataset)):
                    return chosen
        offset += 1
    return chosen


def evaluate_capabilities(model, *, out, step, observation_packs, bounds, bank, metrics, stage):
    model = getattr(model, "module", model)
    distributed = torch.distributed.is_initialized()
    rank = torch.distributed.get_rank() if distributed else 0
    world = torch.distributed.get_world_size() if distributed else 1
    device = next(model.parameters()).device
    out = Path(out)
    folder = out / "private/capability" / stage / f"step-{step:07d}"
    own = folder / f"rank-{rank:02d}.json"
    saved = json.loads(own.read_text()) if own.exists() else {}
    dataset = ObservationDataset(out=out, split="val", observation_packs=observation_packs,
                                 model_config=model.config, camera_pixel_bounds=bounds)
    chosen = panel(dataset)
    collator = Alpamayo2EdgeCollator(model.config, max_length=8192, pad_to_fixed_length=False)
    was_training = model.training
    model.eval()
    try:
        with ProcessPoolExecutor(2, mp_context=multiprocessing.get_context("spawn"),
                                 initializer=init_simulator, initargs=(bank, metrics)) as pool:
            for position in chosen[rank::world]:
                number = int(dataset.rows[position]["row"])
                if str(number) in saved:
                    continue
                packed = collator([dataset[position]])
                data = move(dict(tokenized_data=packed["tokenized_data"], **packed["traj_data"]), device)
                generator = torch.Generator(device=device).manual_seed(390803 + number)
                with torch.no_grad(), torch.autocast(device.type, dtype=torch.bfloat16):
                    context = prefill(model, data)
                    # Two independent keys, shared across requests to isolate
                    # the effect of the condition. Not an RL gradient baseline.
                    initial = torch.randn((2, 40, 2), device=device, generator=generator)
                    value = initial.repeat(30, 1, 1)
                    intents = torch.arange(30, device=device).repeat_interleave(2)
                    times = torch.linspace(0, 1, 11, device=device)
                    for index in range(10):
                        parts = []
                        for first in range(0, 60, 8):
                            sl = slice(first, first + 8)
                            parts.append(value[sl] + (times[index + 1] - times[index]) *
                                         velocity(model, context, value[sl], times[index], intents[sl]))
                        value = torch.cat(parts)
                    plans = decode(model, context, value)
                saved[str(number)] = pool.submit(measure, (number, plans)).result()
                atomic(own, saved)
    finally:
        model.train(was_training)
    if distributed:
        torch.distributed.barrier()
    if rank == 0:
        totals = {}
        n = 0
        for other in range(world):
            records = json.loads((folder / f"rank-{other:02d}.json").read_text())
            n += len(records)
            for record in records.values():
                for key, value in record.items():
                    totals[key] = (np.asarray(totals.get(key, np.zeros(30))) + value).tolist()
        result = dict(protocol="official_validation_fixed512_native_30x2_requests", stage=stage, step=step,
                      scenes=n, requested_trajectories=60 * n, simulator_batches=n, simulator_proposals=61 * n,
                      vlm_prefills=n, native_flow_transitions=600 * n, counts=totals,
                      noise="two_independent_initial_keys_shared_across_requests", learned_scorer=False,
                      legality_missing_is_unknown=True, controls_optimization=False)
        atomic(out / "public" / stage / "capability" / f"step-{step:07d}.json", result)
    if distributed:
        torch.distributed.barrier()

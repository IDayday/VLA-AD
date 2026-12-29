"""Native K=1 NAVSIM V1 validation of the learned intent/action policy.

No candidate ranking, future input, learned reward, or test-time selection.
Each scene produces one neural trajectory and genuine simulator feedback.
"""
from concurrent.futures import ProcessPoolExecutor
import json
import lzma
import multiprocessing
from pathlib import Path
import pickle

import numpy as np
import torch

from alpamayo2edge_sft.processor import Alpamayo2EdgeCollator
from data39 import ObservationDataset, TestObservationDataset
from review39 import atomic

_cpu = None


def cpu_init(bank, metrics, split="val"):
    global _cpu
    import tracking19
    tracking19.init()
    rows = json.loads((Path(bank) / ("meta/test_s0.json" if split == "test" else "meta/train103.json")).read_text())
    _cpu = tracking19, rows, Path(metrics)


def score(task):
    index, trajectory = task
    tr, rows, root = _cpu
    row = rows[index]
    path = root / row["log"] / "unknown" / row["token"] / "metric_cache.pkl"
    with lzma.open(path, "rb") as stream:
        cache = pickle.load(stream)
    result = tr.pdm_score_batch_same_cache(cache, trajectory[None], tr.sampling,
                                         tr.sim, tr.scorer, use_exact_array_conversion=False)[0]
    return [result.score, result.no_at_fault_collisions, result.drivable_area_compliance,
            result.ego_progress, result.time_to_collision_within_bound,
            result.comfort, result.driving_direction_compliance]


def move(value, device):
    if isinstance(value, torch.Tensor):
        return value.to(device)
    if isinstance(value, dict):
        return {key: move(item, device) for key, item in value.items()}
    return value


def validate_native(model, *, out, step, observation_packs, bounds, bank, metrics, seed=901931, stage="sft", split="val"):
    model = getattr(model, "module", model)
    distributed = torch.distributed.is_initialized()
    rank = torch.distributed.get_rank() if distributed else 0
    world = torch.distributed.get_world_size() if distributed else 1
    device = next(model.parameters()).device
    out = Path(out)
    folder = out / ("private/native-test" if split == "test" else
                    "private/native-val" if stage == "sft" else "private/rl-native-val") / f"step-{step:07d}"
    own = folder / f"rank-{rank:02d}.json"
    saved = json.loads(own.read_text()) if own.exists() else {}
    dataset_class = TestObservationDataset if split == "test" else ObservationDataset
    dataset = dataset_class(out=out, split=split, observation_packs=observation_packs,
                            model_config=model.config, camera_pixel_bounds=bounds, seed=seed)
    collator = Alpamayo2EdgeCollator(model.config, max_length=8192, pad_to_fixed_length=False)
    was_training = model.training
    model.eval()
    pending = []
    try:
        with ProcessPoolExecutor(2, mp_context=multiprocessing.get_context("spawn"),
                                 initializer=cpu_init, initargs=(bank, metrics, split)) as pool:
            for position in range(rank, len(dataset), world):
                number = int(dataset.rows[position]["row"])
                if str(number) in saved:
                    continue
                batch = collator([dataset[position]])
                data = dict(tokenized_data=batch["tokenized_data"], **batch["traj_data"])
                data = move(data, device)
                generator = torch.Generator(device=device).manual_seed(seed + number + 390001)
                with torch.inference_mode(), torch.autocast(device.type, dtype=torch.bfloat16):
                    (xyz, rot, _), request = model.sample_native(data, generator=generator)
                xyz = xyz.float().reshape(40, 3).cpu().numpy()
                rot = rot.float().reshape(40, 3, 3).cpu().numpy()
                yaw = np.arctan2(rot[:, 1, 0], rot[:, 0, 0])
                trajectory = np.column_stack((xyz[:, :2], yaw))[4::5]
                pending.append((number, int(request.reshape(-1)[0]), pool.submit(score, (number, trajectory))))
                if len(pending) >= 4:
                    index, request_id, future = pending.pop(0)
                    saved[str(index)] = dict(score=future.result(), request=request_id)
                    if len(saved) % 32 == 0:
                        atomic(own, saved)
                        print("NATIVE_VAL_PROGRESS", step, rank, len(saved), flush=True)
            for index, request_id, future in pending:
                saved[str(index)] = dict(score=future.result(), request=request_id)
            atomic(own, saved)
    finally:
        model.train(was_training)
    if distributed:
        torch.distributed.barrier()
    if rank == 0:
        # Aggregate the native double-precision CPU measurements, rather than
        # accumulating many scene scores in GPU FP32 before reporting PDMS.
        total = np.zeros(38, np.float64)
        for other in range(world):
            records = json.loads((folder / f"rank-{other:02d}.json").read_text())
            for value in records.values():
                total[0] += 1
                total[1:8] += value["score"]
                total[8 + value["request"]] += 1
        values = total.tolist()
        result = dict(protocol="NAVSIM_V1_NavTest_native_K1" if split == "test" else "NAVSIM_V1_official_validation_native_K1", step=step,
                      scenes=int(values[0]), metric_names=["pdms", "nc", "dac", "progress", "ttc", "comfort", "direction"],
                      metric_sums=values[1:8], request_counts=[int(v) for v in values[8:]],
                      neural_trajectories=int(values[0]), vlm_prefills=int(values[0]),
                      native_flow_transitions=10 * int(values[0]), simulator_batches=int(values[0]),
                      simulator_proposals=2 * int(values[0]), learned_scorer=False,
                      candidate_reranking=False, sampling_seed=seed + 390001,
                      counter_scope="completed_unique_scene_evaluations")
        atomic(out / "public" / stage / ("native-test" if split == "test" else "native-val") / f"step-{step:07d}.json", result)
    if distributed:
        torch.distributed.barrier()

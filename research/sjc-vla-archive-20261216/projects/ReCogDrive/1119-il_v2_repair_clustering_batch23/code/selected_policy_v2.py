"""Prepare the union of ordinary choices and execute only missing S1-S4 plans."""
import argparse
import concurrent.futures as cf
from contextlib import ExitStack
import hashlib
import multiprocessing as mp
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "frozen/workflow_v1"))
from b21_native_setup_v1 import B16, B22, NV, native_setup, progress, read, ref, save, stamp

from five_noise_reuse import SphericalFeedback

PHYSICAL = B16 / "resources/PHYSICAL_INPUTS.json"


def context(config, population, choice_manifest):
    cfg = read(config)
    expected = np.sort(np.asarray(read(NV / "resources/DATA.json")["indices"][population], np.int64))
    records = []
    for path in choice_manifest:
        decision = read(path)
        assert decision["population"] == population
        assert decision["scenes"] == len(expected) and not decision["engineering_only"]
        for row in decision["rows"]:
            with np.load(row["result"]["path"], allow_pickle=False) as data:
                assert np.array_equal(data["indices"], expected)
                choice = data["choice"].astype(np.int64)
                assert (0 <= choice).all() and (choice <= cfg["K"]).all()
            records.append(choice)
    cube = np.stack(records, axis=1)
    pairs = [np.unique(row).tolist() for row in cube]
    return cfg, expected, pairs


def cache_path(index, delta, root):
    # The directory incorporates the frozen inputs, G and official scoring protocol.
    key = hashlib.sha256(delta.tobytes(order="C")).hexdigest()
    return root / f"{int(index):06d}" / (key + ".npz")


def score_init():
    native_setup(f"selected_policy_cpu/{os.getpid()}", "v2")
    from b13_v2_fast_score import initialize
    initialize()


def score_rows(case, rows):
    import lzma
    import pickle

    import b13_v2_metric as metric
    from navsim.common.dataclasses import Trajectory
    from navsim.evaluate.pdm_score import pdm_score

    cache = pickle.load(lzma.open(case["cache"], "rb"))
    metric.SCORER.begin((case["population"], case["token"]))
    for path, plans in rows:
        states, terms = [], []
        for plan in plans:
            score, state = pdm_score(cache, Trajectory(plan), metric.SAMPLING, metric.SIM,
                                     metric.SCORER, metric.TRAFFIC)
            row = score.iloc[0].to_dict()
            assert state.dtype == np.float64 and np.isfinite(state).all()
            states.append(state)
            terms.append([metric.final(row, v) for v in (0., 1., float("nan"))])
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
        with tmp.open("wb") as f:
            np.savez(f, noises=np.arange(1, 5), states=states, terms=terms, plans=plans,
                     start=cache.timepoint.time_s, token=case["token"])
        tmp.replace(path)
    return len(rows)


def worker(a):
    native_setup(f"selected_policy_gpu/{a.out.name}/{a.rank}/{os.getpid()}")
    import torch
    from b13_il_library import Inputs, head
    from b10_driver_teacher import sample_chain

    sys.path.insert(0, str(B22 / "frozen/feedback_v1"))
    from b16_cross_kv import CrossKV

    cfg, indices, requests = context(a.config, a.population, a.choices)
    delta_all = np.load(cfg["delta_path"], mmap_mode="r")
    physical = read(PHYSICAL)
    cases = read(physical["cases"]["path"])["cases"]
    conditions = Inputs(physical["driver_conditions"]["path"])
    folder = a.out / f"rank{a.rank:03d}"
    folder.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = head()
    kv_cache = CrossKV(model)
    before = time.monotonic()
    cpu = time.process_time()
    done = 0
    created = 0
    reused = 0
    base_skips = 0
    cache = cache_root()
    historical = SphericalFeedback(cfg)
    legacy_skips = 0
    row_numbers = range(a.rank, len(indices), a.world)
    with cf.ProcessPoolExecutor(2, mp_context=mp.get_context("spawn"), initializer=score_init) as pool:
        pending = []

        def commit_job(future):
            nonlocal done, created
            if future is not None:
                created += future.result()
            done += 1
            if done % 8 == 0:
                save(folder / "LIVE.json", dict(done=done, created=created, reused=reused,
                                               total=len(row_numbers)), replace=True)

        for position in row_numbers:
            i = int(indices[position])
            case = cases[i]
            assert case["global_index"] == i and case["population"] == a.population
            deltas = delta_all if delta_all.ndim == 2 else delta_all[i]
            work = []
            for slot in requests[position]:
                delta = np.asarray(deltas[slot], dtype=np.float32)
                if not delta.any():
                    base_skips += 1
                    continue
                if historical.matches(slot,delta):
                    legacy_skips += 1
                    continue
                path = cache_path(i, delta, cache)
                if path.exists():
                    reused += 1
                    continue
                if any(row[0] == path for row in work):
                    continue
                work.append((path, delta))
            if not work:
                commit_job(None)
                continue
            condition = conditions.one(i)
            z = torch.from_numpy(condition["z"]).cuda()[None]
            mask = torch.from_numpy(condition["mask"]).cuda()[None, :, None].float()
            aux = torch.from_numpy(condition["aux"]).cuda()[None]
            rows = []
            with torch.no_grad():
                for path, delta in work:
                    edited = z + mask * torch.from_numpy(delta.copy()).cuda()[None, None]
                    plans = []
                    for noise in range(1, 5):
                        kv_cache.begin(True)
                        try:
                            _, plan = sample_chain(model, edited, aux, case["token"], noise=noise)
                        finally:
                            kv_cache.end()
                        plans.append(plan.cpu().numpy())
                    rows.append((path, np.asarray(plans, np.float32)))
            pending.append(pool.submit(score_rows, case, rows))
            if len(pending) >= 5:
                commit_job(pending.pop(0))
        for future in pending:
            commit_job(future)
    torch.cuda.synchronize()
    assert done == len(row_numbers)
    save(folder / "COMPLETE.json", dict(status="COMPLETE_B23_SELECTED_RANK", done=done,
                                      actual_G5_calls=4 * created, reused_slots=reused, base_skips=base_skips, legacy_skips=legacy_skips,
                                      wall_seconds=time.monotonic() - before, CPU_seconds=time.process_time()-cpu,
                                      peak_GPU_bytes=torch.cuda.max_memory_allocated()))
    print(a.population, a.rank, done, created, reused, flush=True)


def cache_root():
    identity = ref(PHYSICAL)["sha256"][:16]
    return ROOT / "selected_policy_cache" / f"v1_{identity}"


def launch(a):
    devices = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
    assert len(devices) == 16 or (a.dsw and len(devices) == 1)
    _, indices, _ = context(a.config, a.population, a.choices)
    a.out.mkdir(parents=True, exist_ok=False)
    before = time.monotonic()
    with ExitStack() as stack:
        children = []
        try:
            world = len(devices) * a.processes
            for rank, device in enumerate(devices * a.processes):
                log = stack.enter_context((a.out / f"rank{rank:03d}.log").open("x"))
                cmd = [sys.executable, "-u", "-B", __file__, "worker", str(a.config), a.population,
                       str(a.out), *map(str, a.choices), "--rank", str(rank), "--world", str(world)]
                children.append(subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT,
                                                 env=dict(os.environ, CUDA_VISIBLE_DEVICES=device)))
            last = -1
            while any(child.poll() is None for child in children):
                failed = [i for i, child in enumerate(children) if child.poll() not in (None, 0)]
                if failed:
                    raise RuntimeError(f"Selected evaluation failed in ranks {failed}")
                done = 0
                for rank in range(world):
                    folder = a.out / f"rank{rank:03d}"
                    for name in ("COMPLETE.json", "LIVE.json"):
                        path = folder / name
                        if path.exists():
                            done += read(path)["done"]
                            break
                if done != last:
                    progress(done, len(indices), f"B23_selected_G5_{a.population}")
                    last = done
                time.sleep(10)
            assert all(child.returncode == 0 for child in children)
        finally:
            for child in children:
                if child.poll() is None:
                    child.terminate()
            for child in children:
                child.wait()
    records = [read(a.out / f"rank{rank:03d}/COMPLETE.json") for rank in range(world)]
    assert sum(r["done"] for r in records) == len(indices)
    elapsed = time.monotonic() - before
    save(a.out / "COMPLETE.json", dict(status="COMPLETE_B23_SELECTED_FOUR_EXTRA_NOISES",
                                      population=a.population, original_G_times=[1, 2, 3, 4],
                                      scenes=len(indices), actual_G5_calls=sum(r["actual_G5_calls"] for r in records),
                                      wall_seconds=elapsed, GPU_hours=elapsed * len(devices) / 3600,
                                      historical_five_noise_slots_reused=sum(r["legacy_skips"] for r in records),
                                      cache=str(cache_root()), choices=[ref(p) for p in a.choices],
                                      peak_GPU_bytes=max(r["peak_GPU_bytes"] for r in records)))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["worker", "launch"])
    p.add_argument("config", type=Path)
    p.add_argument("population", choices=["TRAIN", "TUNE", "TEST"])
    p.add_argument("out", type=Path)
    p.add_argument("choices", type=Path, nargs="+")
    p.add_argument("--rank", type=int, default=0)
    p.add_argument("--world", type=int, default=1)
    p.add_argument("--processes", type=int, default=2)
    p.add_argument("--dsw", action="store_true")
    a = p.parse_args()
    (worker if a.mode == "worker" else launch)(a)

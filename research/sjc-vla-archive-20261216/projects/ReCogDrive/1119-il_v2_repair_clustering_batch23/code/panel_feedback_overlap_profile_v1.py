"""Run TRAIN-only S0 panel feedback, once per scene and distinct physical edit."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
import multiprocessing as mp
from pathlib import Path
import os
import subprocess
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "frozen/workflow_v1"))
from b21_native_setup_v1 import B16, B22, native_setup, progress, read, ref, save, stamp
from s0_feedback_v2 import score_initialize, score_one
from candidate_batch import CandidateSampler

PHYSICAL = B16 / "resources/PHYSICAL_INPUTS.json"


def selection(a):
    d = read(a.manifest)
    ids = np.asarray(d["scene_indices"], np.int64)
    if a.limit:
        ids = ids[:a.limit]
    return d, ids


def worker(a):
    native_setup(f"panel/{a.out.name}/{a.rank}/{os.getpid()}")
    import torch
    from b13_il_library import Inputs, head

    sys.path.insert(0, str(B22 / "frozen/feedback_v1"))
    from b16_cross_kv import CrossKV

    start = time.monotonic()
    cpu = time.process_time()
    panel, ids = selection(a)
    ids = ids[a.rank :: a.world]
    assert panel["only_TRAIN"]
    fixed = np.load(panel["delta"]["path"], mmap_mode="r") if "delta" in panel else None
    if fixed is None:
        package = np.load(panel["request_vectors"]["path"], allow_pickle=False)
        pointers = {int(k): (int(l), int(r)) for k, l, r in zip(package["indices"], package["starts"][:-1], package["starts"][1:])}
        flat = package["vectors"]
    physical = read(PHYSICAL)
    cases = read(physical["cases"]["path"])["cases"]
    inputs = Inputs(physical["driver_conditions"]["path"])
    source = read(read(B16 / "resources/NEW_BASELINE.json")["feedback"]["path"])
    base = np.load(source["arrays"]["trajectories"], mmap_mode="r")
    rank_out = a.out / f"rank{a.rank:03d}"
    rank_out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = head()
    kv = CrossKV(model)
    done, calls = 0, 0
    wait_seconds = read_seconds = generate_seconds = commit_seconds = 0.
    with ProcessPoolExecutor(a.scorers, mp_context=mp.get_context("spawn"), initializer=score_initialize) as pool:
        pending = []

        def finish(item):
            nonlocal done, wait_seconds, commit_seconds
            i, plans, future = item
            waited=time.monotonic()
            scored = future.result()
            wrote=time.monotonic()
            wait_seconds += wrote-waited
            path = rank_out / f"{i:06d}.npz"
            temp = path.with_suffix(".tmp")
            with temp.open("wb") as f:
                np.savez(f, index=i, trajectories=plans, **scored)
            temp.replace(path)
            commit_seconds += time.monotonic()-wrote
            done += 1
            if done % 4 == 0:
                save(rank_out / "LIVE.json", dict(done=done, total=len(ids), G5_calls=calls), replace=True)

        for i in ids:
            i = int(i)
            if (rank_out / f"{i:06d}.npz").exists():
                with np.load(rank_out / f"{i:06d}.npz", allow_pickle=False) as prior:
                    assert int(prior["index"]) == i and np.isfinite(prior["terms"]).all()
                done += 1
                continue
            case = cases[i]
            assert case["population"] == "TRAIN"
            began_read = time.monotonic()
            data = inputs.one(i)
            read_seconds += time.monotonic()-began_read
            began_generate = time.monotonic()
            z = torch.from_numpy(data["z"]).cuda()[None]
            mask = torch.from_numpy(data["mask"]).cuda()[None, :, None].float()
            aux = torch.from_numpy(data["aux"]).cuda()[None]
            deltas = fixed if fixed is not None else flat[slice(*pointers[i])]
            assert not deltas[0].any()
            edits = torch.from_numpy(deltas.copy()).cuda()
            plans = [np.asarray(base[i, 0, 0]).copy()]
            with torch.no_grad():
                sampler = CandidateSampler(model, z, aux, case["token"])
                for chunk in edits[1:].split(a.candidate_batch):
                    kv.begin(True)
                    try:
                        _, candidate_plans = sampler.sample(z + mask * chunk[:,None], noise=0)
                    finally:
                        kv.end()
                    plans.extend(candidate_plans.cpu().numpy())
                    calls += len(chunk)
            plans = np.asarray(plans, np.float32)
            generate_seconds += time.monotonic()-began_generate
            pending.append((i, plans, pool.submit(score_one, case, plans)))
            if len(pending) >= 2*a.scorers:
                finish(pending.pop(0))
        for item in pending:
            finish(item)
    assert done == len(ids)
    save(rank_out / "COMPLETE.json", dict(status="COMPLETE_B23_TRAIN_PANEL_RANK", done=done, time=stamp(),
         indices=ids.tolist(), actual_G5_calls=calls, peak_GPU_bytes=torch.cuda.max_memory_allocated(),
         manifest=ref(a.manifest), CPU_seconds=time.process_time()-cpu, wall_seconds=time.monotonic()-start,
         scorer_processes=a.scorers, read_seconds=read_seconds, generate_and_transfer_seconds=generate_seconds,
         scorer_wait_seconds=wait_seconds, output_write_seconds=commit_seconds))


def launch(a):
    dev = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
    assert len(dev) == (1 if a.dsw else 16)
    _, ids = selection(a)
    a.out.mkdir(parents=True, exist_ok=True)
    workers = len(dev) * a.processes
    start = time.monotonic()
    with ExitStack() as stack:
        children = []
        try:
            for rank, device in enumerate(dev * a.processes):
                log = stack.enter_context((a.out / f"rank{rank:03d}.log").open("x"))
                cmd = [sys.executable, "-B", "-u", __file__, "worker", str(a.manifest), str(a.out),
                       "--rank", str(rank), "--world", str(workers), "--limit", str(a.limit),
                       "--candidate-batch", str(a.candidate_batch),"--scorers",str(a.scorers)]
                children.append(subprocess.Popen(cmd, env=dict(os.environ, CUDA_VISIBLE_DEVICES=device),
                                                 stdout=log, stderr=subprocess.STDOUT))
            last = -1
            while any(p.poll() is None for p in children):
                failed = [i for i,p in enumerate(children) if p.poll() not in (None,0)]
                if failed:
                    raise RuntimeError(f"Panel feedback failed in ranks {failed}")
                reported = 0
                for rank in range(workers):
                    folder = a.out / f"rank{rank:03d}"
                    for name in ("COMPLETE.json", "LIVE.json"):
                        path = folder / name
                        if path.is_file():
                            reported += read(path)["done"]
                            break
                if reported != last:
                    progress(reported, len(ids), "B23_TRAIN_S0_panel")
                    last = reported
                time.sleep(3 if a.dsw else 10)
            assert all(p.returncode == 0 for p in children)
        finally:
            for p in children:
                if p.poll() is None:
                    p.terminate()
            for p in children:
                p.wait()
    receipts = [read(a.out / f"rank{rank:03d}/COMPLETE.json") for rank in range(workers)]
    assert sorted(i for r in receipts for i in r["indices"]) == ids.tolist()
    elapsed = time.monotonic() - start
    save(a.out / "COMPLETE.json", dict(status="PASS_B23_TRAIN_PANEL_S0", time=stamp(), scenes=len(ids),
         manifest=ref(a.manifest), G5_calls=sum(r["actual_G5_calls"] for r in receipts), only_TRAIN=True,
         wall_seconds=elapsed, GPU_hours=len(dev)*elapsed/3600, engineering=bool(a.limit),
         peak_GPU_bytes=max(r["peak_GPU_bytes"] for r in receipts)))
    print(a.out, len(ids), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["worker","launch"])
    p.add_argument("manifest", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--rank", type=int, default=0)
    p.add_argument("--world", type=int, default=1)
    p.add_argument("--processes", type=int, default=2)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--dsw", action="store_true")
    p.add_argument("--candidate-batch", type=int, default=4)
    p.add_argument("--scorers", type=int, choices=(2,3,4), default=2)
    a = p.parse_args()
    (worker if a.mode == "worker" else launch)(a)

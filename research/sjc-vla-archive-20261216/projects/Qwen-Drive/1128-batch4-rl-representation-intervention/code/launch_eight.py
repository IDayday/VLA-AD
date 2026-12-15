"""Run one eight-card worker on the common phase checkpoints."""
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
import os
from pathlib import Path
import subprocess
import sys
import time

from cpfs_claims import cpu_score, exclusive
from optimized_pipeline import qualify
from pipeline import coord, cpu_init, get_done, settings
from prepare import PROJECT, TASK, WORK, read, write
from summarize import finish

NODE = "dlcodvw972lndntg-master-0"
DEVICE_COUNT = 8
LANES = 4


def start(program, args, device, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as stream:
        return subprocess.Popen([sys.executable, "-B", str(TASK/"code"/program), *args],
                                env=os.environ | {"CUDA_VISIBLE_DEVICES": device},
                                stdout=stream, stderr=subprocess.STDOUT)


def stop(workers):
    for worker in workers:
        if worker.poll() is None:
            worker.terminate()
    for worker in workers:
        worker.wait()


def native_gate(devices):
    directory = f"gate-{NODE}"
    root = WORK/directory
    marker = root/"acceptance.json"
    if marker.exists():
        assert read(marker)["cards"] == DEVICE_COUNT
        return
    workers = []
    try:
        for rank, device in enumerate(devices * LANES):
            workers.append(start("smoke.py", [str(rank), directory], device, root/f"rank-{rank}.log"))
        failed = [rank for rank, worker in enumerate(workers) if worker.wait() != 0]
        if failed:
            raise RuntimeError(f"Native smoke mismatches in ranks {failed} under {root}")
        assert all(read(root/f"rank-{i}.json")["status"] == "accepted" for i in range(len(workers)))
        write(marker, {"status":"accepted", "cards":DEVICE_COUNT, "lanes_per_card":LANES,
                       "case_and_intervention_parity":True})
    finally:
        stop(workers)


def launch(phase):
    assert os.environ["COMPUTE_POOL_NODE"] == NODE
    devices = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
    assert len(set(devices)) == DEVICE_COUNT
    assert Path("/usr/local/PPU_SDK/CUDA_SDK/targets/x86_64-linux/lib/libcudart.so.12.9.37").is_file()
    if (WORK/phase/"acceptance.json").exists():
        return

    native_gate(devices)
    os.environ["BATCH4_LANES"] = str(LANES)
    os.environ["BATCH4_REUSE_PREFILL"] = "1" if qualify(devices) else "0"
    tokens, names, seeds = settings(phase)
    root, layout = coord(phase, tokens, names)
    candidates = {(t,i):batch for t,i,batch in layout}
    expected = set(candidates)
    total = len(tokens)*len(names)*len(seeds)
    sys.path.insert(0,str(PROJECT.parent/"compute-pool"))
    from poollib.monitor import progress

    workers = []
    pending = {}
    assigned = devices*LANES
    with ProcessPoolExecutor(16,mp_context=mp.get_context("spawn"),initializer=cpu_init) as cpus:
        try:
            for rank, device in enumerate(assigned):
                args = ["gpu", phase, str(rank), str(len(assigned))]
                workers.append(start("shared_claim_pipeline.py", args, device, root/"workers"/NODE/f"{rank:02}.log"))
            begin = time.monotonic()
            while True:
                for key, future in list(pending.items()):
                    if future.done():
                        future.result()
                        del pending[key]
                done = get_done(root/"scores")
                inferred = get_done(root/"predictions")
                assert done <= inferred <= expected
                completed = sum(len(candidates[k])*len(seeds) for k in done)
                generated = sum(len(candidates[k])*len(seeds) for k in inferred)
                write(root/f"live-{NODE}.json", {"scored":completed, "total":total, "generated":generated,
                      "seconds":time.monotonic()-begin, "node":NODE, "phase":phase,"unix":time.time()})
                progress(completed, total, phase)
                failed = [rank for rank, worker in enumerate(workers) if worker.poll() not in (None,0)]
                if failed:
                    raise RuntimeError(f"Failed GPU lanes {failed} under {root/'workers'/NODE}")
                if done == expected and not pending:
                    break
                if all(worker.poll() is not None for worker in workers) and inferred != expected:
                    raise RuntimeError("GPU lanes exited before all inference finished")
                todo = sorted(inferred-done-pending.keys())
                for token, part in todo[:max(0,32-len(pending))]:
                    pending[token,part] = cpus.submit(cpu_score, root, token, part, candidates[token,part], seeds)
                time.sleep(4)
        finally:
            stop(workers)
    with exclusive(root/"finish.lock", wait=True):
        if not (root/"acceptance.json").exists():
            finish(phase)


if __name__ == "__main__":
    launch(sys.argv[1])

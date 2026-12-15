"""Pack NAVTRAIN's dense counterfactual training table into sequential shards.

Keep sorted scene identities alongside each shard. Bounded quantization affects
the smooth progress target only; keep its original float16 values separately.
"""
import argparse
import concurrent.futures as futures
import hashlib
import json
import os
from pathlib import Path
import socket
import time

import numpy as np


SOURCE = Path("/mnt/zhangt_workspace/ddp_drs_assets/drivesuprim/static_scores_navtrain_sharded")
CATALOG = Path("/mnt/workspace/ReCogDrive/1102-navsim_v2_epdms_evaluation/resources/DATA.json")
METRICS = ("no_at_fault_collisions", "drivable_area_compliance", "time_to_collision_within_bound",
           "ego_progress", "driving_direction_compliance", "lane_keeping",
           "traffic_light_compliance", "history_comfort")


def atomic_json(path, data):
    pending = path.with_suffix(".pending")
    pending.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    pending.replace(path)


def pack_chunk(index, rows, out):
    directory = out / f"chunk-{index:04d}"
    directory.mkdir(exist_ok=True)
    token = np.array([row["token"] for row in rows])
    done = directory / "complete.json"
    if done.exists():
        if not np.array_equal(np.load(directory / "token.npy"), token):
            raise ValueError(f"Conflicting chunk {directory}")
        return len(rows)
    metrics = np.empty((len(rows), len(METRICS), 8192), np.uint8)
    progress = np.empty((len(rows), 8192), np.float16)
    for i, t in enumerate(token):
        with np.load(SOURCE / "train" / f"{t}.npz") as z:
            values = np.stack([z[name] for name in METRICS])
        if values.shape != metrics.shape[1:] or not np.isfinite(values).all() or values.min() < 0 or values.max() > 1:
            raise ValueError(f"Invalid dense label for {t}")
        progress[i] = values[3]
        if not np.array_equal(progress[i].astype(values.dtype), values[3]):
            raise ValueError(f"Unexpected source precision {t}")
        metrics[i] = np.rint(values * 250).astype(np.uint8)
        # All non-progress metrics in the released table use discrete grades.
        if not np.array_equal(np.delete(metrics[i], 3, axis=0).astype(np.float32)/250,
                              np.delete(values, 3, axis=0)):
            raise ValueError(f"Unexpected non-discrete subscore {t}")
    for name, value in (("token", token), ("progress", progress), ("metrics", metrics)):
        tmp = directory / (name + ".pending.npy")
        np.save(tmp, value)
        tmp.replace(directory / (name + ".npy"))
    atomic_json(done, {"count": len(rows), "first": str(token[0]), "last": str(token[-1])})
    return len(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--splits", nargs="+", choices=["TRAIN", "TUNE"], default=["TRAIN", "TUNE"])
    p.add_argument("--chunk", type=int, default=256)
    p.add_argument("--workers", type=int, default=32)
    p.add_argument("--per-split", type=int)
    p.add_argument("--dlc", action="store_true")
    args = p.parse_args()
    if args.dlc and socket.gethostname() != "dlcapsaa397jh5ti-master-0":
        raise RuntimeError(f"Wrong node {socket.gethostname()}")
    args.out.mkdir(parents=True, exist_ok=True)
    source_hash = hashlib.sha256(CATALOG.read_bytes()).hexdigest()
    catalog = json.loads(CATALOG.read_text())
    seen = set()
    start = time.monotonic()
    total = 0
    for split in args.splits:
        rows = sorted((catalog["rows"][i] for i in catalog["indices"][split]), key=lambda r: r["token"])
        if args.per_split:
            rows = rows[:args.per_split]
        if len({r["token"] for r in rows}) != len(rows) or seen.intersection(r["session"] for r in rows):
            raise ValueError(f"Unexpected split overlap at {split}")
        seen.update(r["session"] for r in rows)
        out = args.out / split
        out.mkdir(exist_ok=True)
        jobs = list(enumerate(rows[i:i+args.chunk] for i in range(0, len(rows), args.chunk)))
        with futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
            tasks = [pool.submit(pack_chunk, i, part, out) for i, part in jobs]
            loaded = 0
            for j, task in enumerate(futures.as_completed(tasks)):
                loaded += task.result()
                if j % 10 == 0:
                    print(json.dumps({"split":split,"rows":loaded,"total":len(rows),
                                      "wall_s":round(time.monotonic()-start,1)}),flush=True)
        if loaded != len(rows):
            raise RuntimeError("Short pack")
        total += loaded
        atomic_json(out / "index.json", {"split":split,"count":loaded,"metrics":METRICS,
                    "encoding":"uint8 / 250; exact smooth EP in progress.npy",
                    "chunks":len(jobs),"chunk_size":args.chunk,"source":str(SOURCE),
                    "catalog_sha256":source_hash,"catalog":str(CATALOG)})
    atomic_json(args.out / "complete.json", {"rows":total,"splits":args.splits,
                "node":socket.gethostname(),"wall_s":time.monotonic()-start})


if __name__ == "__main__":
    main()

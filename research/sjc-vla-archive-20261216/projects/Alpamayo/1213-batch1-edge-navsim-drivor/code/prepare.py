"""Bind original split rows and extract NAVSIM targets and current ego dynamics."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import math
import pickle
import random
from pathlib import Path

from assets import BATCH4, ROOT, SPLITS, V1_TRAIN_CACHE, V2_RUN, read, sha, write


def pose(frame):
    w, x, y, z = frame["ego2global_rotation"]
    px, py, _ = frame["ego2global_translation"]
    return px, py, math.atan2(2 * (w*z + x*y), w*w + x*x - y*y - z*z)


def prepare_log(item):
    (split, log), (source, rows) = item
    dest = ROOT / "work/data" / split / (log + ".json")
    if dest.exists():
        return len(read(dest))
    with Path(source).open("rb") as stream:
        frames = pickle.load(stream)
    output = {}
    for token, index in rows:
        frame = frames[index]
        assert frame["token"] == token
        command = list(map(float, frame["driving_command"]))
        ego = [0., 0., 0., *map(float, frame["ego_dynamic_state"]), *command]
        assert len(ego) == 11 and all(map(math.isfinite, ego)) and sum(command) == 1, token
        if split == "TEST":
            output[str(index)] = dict(token=token, ego=ego)
            continue
        ox, oy, oh = pose(frame)
        c, s = math.cos(oh), math.sin(oh)
        future = []
        for next_frame in frames[index+1:index+9]:
            px, py, heading = pose(next_frame)
            dx, dy, dh = px-ox, py-oy, heading-oh
            future.append([c*dx+s*dy, -s*dx+c*dy, math.atan2(math.sin(dh), math.cos(dh))])
        assert len(future) == 8 and all(math.isfinite(v) for f in future for v in f), token
        output[str(index)] = dict(token=token, ego=ego, future=future)
    write(dest, output)
    return len(output)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    source = read(V2_RUN / "resources/DATA.json")
    data = {row["token"]: row for row in source["rows"]}
    summary = read(BATCH4 / "work/index/summary.json")
    test = read(BATCH4 / "selection/index/accepted.json")
    groups = defaultdict(lambda: (None, []))
    cache_checks = []
    for split, path in SPLITS.items():
        expected = test[split]["sha256"] if split == "TEST" else summary["sha256"][split]
        assert sha(path) == expected, split
        rows = read(path)
        if args.smoke:
            choose = random.Random(2)
            rows = choose.sample(rows, 768 if split == "TRAIN" else 4)
            write(ROOT / f"work/data/smoke-{split}.json", rows)
            wanted = {log for _, log, _ in rows}
            rows = [row for row in read(path) if row[1] in wanted]
        for token, log, index in rows:
            record = data[token]
            assert record["log_name"] == log and record["frame_index"] == index
            key = (split, log)
            if key not in groups:
                groups[key] = (record["raw_path"], [])
            groups[key][1].append((token, index))
        if split == "TRAIN":
            if args.smoke:
                rows = read(ROOT / "work/data/smoke-TRAIN.json")
            for token, log, _ in rows:
                cache_checks.append((str(V1_TRAIN_CACHE / log / "unknown" / token / "metric_cache.pkl"),
                                     str(V2_RUN / "metric_cache_v2" / log / "unknown" / token / "metric_cache.pkl")))
    with ProcessPoolExecutor(args.workers) as pool:
        counts = 0
        for step, count in enumerate(pool.map(prepare_log, groups.items()), 1):
            counts += count
            if step % 50 == 0:
                print(f"logs={step}/{len(groups)} rows={counts}", flush=True)
    from concurrent.futures import ThreadPoolExecutor
    def missing(paths):
        return [path for path in paths if not Path(path).is_file()]
    with ThreadPoolExecutor(min(32, args.workers * 2)) as pool:
        failures = [path for paths in pool.map(missing, cache_checks) for path in paths]
    receipt = dict(status="FAIL" if failures else "PASS", logs=len(groups), rows=counts,
                   train_cache_pairs=len(cache_checks), missing=failures,
                   splits={name: sha(path) for name, path in SPLITS.items()})
    write(ROOT / ("records/data-smoke.json" if args.smoke else "records/data-formal.json"), receipt)
    print({k: v for k, v in receipt.items() if k != "missing"})
    if failures:
        raise RuntimeError(f"{len(failures)} missing caches, first {failures[:3]}")


if __name__ == "__main__":
    main()

"""Check existing NAVSIM V1 cache files and build local read-only path indices."""
from concurrent.futures import ThreadPoolExecutor
import csv
import os
import time
from pathlib import Path

src = Path(os.environ["OLD_METRICS"]).resolve()
out = Path(os.environ["MANEUVERFLOW_WORKSPACE"]) / "cache"


def present(p):
    for _ in range(4):
        try:
            return p.stat().st_size > 100
        except OSError:
            time.sleep(0.3)
    return False


for name, target, n in [
    ("metric_cache", "existing_navtest", 12146),
    ("metric_cache_train", "existing_navtrain", 103288),
]:
    d = src / name
    paths = {}
    for meta in sorted((d / "metadata").glob("*.csv")):
        with meta.open() as f:
            for row in csv.DictReader(f):
                if not row["file_name"]:
                    continue
                tail = Path(row["file_name"]).parts[-4:]
                if (
                    len(tail) != 4
                    or ".." in tail
                    or tail[-1] != "metric_cache.pkl"
                    or Path(*tail).is_absolute()
                ):
                    raise ValueError("Malformed cache entry")
                p = d.joinpath(*tail)
                if paths.setdefault(p.parent.name, p) != p:
                    raise ValueError("Conflicting paths for the same scene")
    if len(paths) != n:
        raise ValueError(f"Expected {n} distinct entries in {name}")
    with ThreadPoolExecutor(16) as pool:
        ok = sum(pool.map(present, paths.values()))
    print(name, ok, n, flush=True)
    if ok != n:
        raise ValueError(f"Incomplete cache in {name}")
    dest = out / target / "metadata"
    dest.mkdir(parents=True, exist_ok=True)
    tmp = dest / "index.tmp"
    with tmp.open("w") as f:
        writer = csv.writer(f)
        writer.writerow(["file_name"])
        writer.writerows([[str(p)] for p in paths.values()])
    tmp.replace(dest / "index.csv")

"""Compare the same stored trajectories and true v2 feedback across DSW schedules."""
import argparse
import json
from pathlib import Path
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def row(folder):
    src = json.loads((folder/"COMPLETE.json").read_text())
    files = {int(p.stem):p for p in folder.glob("rank*/*.npz")}
    assert len(files) == src["scenes"] == 24 and src["G5_calls"] == 4032
    return src, files


def compare(a, b):
    assert a.keys() == b.keys()
    maxima = {}
    exact = {}
    for index, path in a.items():
        with np.load(path, allow_pickle=False) as x, np.load(b[index], allow_pickle=False) as y:
            keys = set(x.files)
            assert set(y.files) == keys
            for k in keys:
                xv,yv = x[k],y[k]
                assert xv.shape == yv.shape and xv.dtype == yv.dtype
                maxima[k] = max(maxima.get(k,0), float(np.max(np.abs(xv-yv))))
                exact[k] = exact.get(k,True) and bool(np.array_equal(xv,yv))
    return maxima, exact


def main(a):
    root = ROOT/"engineering/feedback_concurrency_v1"
    source, baseline = row(root/"p2")
    candidates = {}
    for label in a.variants:
        proof, paths = row(root/label)
        maxima, exact = compare(paths, baseline)
        all_equal = all(exact.values())
        candidates[label] = dict(wall_seconds=proof["wall_seconds"], calls=proof["G5_calls"],
               calls_per_second=proof["G5_calls"]/proof["wall_seconds"],
               relative_throughput=source["wall_seconds"]/proof["wall_seconds"],
               max_allocated_per_worker_bytes=proof["peak_GPU_bytes"], max_abs=maxima, exact=exact,
               strict_equal=all_equal, DSW_fixture_only=True)
    p = root/a.output
    assert not p.exists()
    best = max((k for k in candidates if candidates[k]["strict_equal"]),
               key=lambda k:candidates[k]["calls_per_second"])
    p.write_text(json.dumps(dict(status="PASS_B23_DSW_THROUGHPUT_AUDIT", selection_strict=best,
           only_use_bit_identical_fast_path=True, variants=candidates),indent=2)+"\n")
    print({k:(round(v["calls_per_second"],2),v["strict_equal"]) for k,v in candidates.items()},flush=True)


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--variants",nargs="+",default=["p2","p3","p4","reuse_noise","batch4"])
    p.add_argument("--output",default="ACCEPTED_PROFILE_V1.json")
    main(p.parse_args())

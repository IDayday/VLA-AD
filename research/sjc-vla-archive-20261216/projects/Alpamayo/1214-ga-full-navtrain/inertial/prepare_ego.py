"""Publish an ego-only manifest for causal ranking on the complete NAVTEST roster."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import lzma
import os
import pickle
from pathlib import Path
import time

from common import BATCH4, COVERAGE, EGO_ACCEPTANCE, EGO_MANIFEST, atomic, read, report_progress
from contract import V2_RUN
from poollib.common import retry, sha
from score import runtime


def extract(case):
    path = V2_RUN / "metric_cache_v2" / case["log_name"] / "unknown" / case["token"] / "metric_cache.pkl"
    cache = pickle.loads(lzma.decompress(retry(path.read_bytes)))
    assert cache.log_name == case["log_name"]
    timestamp = cache.timepoint.time_us
    assert cache.ego_state.time_point.time_us == timestamp
    return case["token"], (cache.ego_state, timestamp, cache.log_name, cache.scene_type)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    source = BATCH4 / "selection/index/TEST-scoring.json"
    cases = read(source)
    assert len(cases) == len({case["token"] for case in cases}) == COVERAGE
    if args.smoke:
        log = cases[0]["log_name"]
        cases = [row for row in cases if row["log_name"] == log]
        output = EGO_MANIFEST.with_name("ego-smoke.pkl")
        receipt = EGO_ACCEPTANCE.with_name("inertial-ego-smoke.json")
    else:
        output, receipt = EGO_MANIFEST, EGO_ACCEPTANCE
    runtime(2)
    started = time.monotonic()
    output.parent.mkdir(exist_ok=True, parents=True)
    rows = {}
    with ProcessPoolExecutor(max_workers=min(len(os.sched_getaffinity(0)) - 1, 24)) as workers:
        for i, (token, value) in enumerate(workers.map(extract, cases, chunksize=12), start=1):
            rows[token] = value
            if i % 128 == 0 or i == len(cases):
                report_progress(i, len(cases), "ego input extraction")
    with output.with_suffix(".tmp").open("wb") as stream:
        pickle.dump(rows, stream, protocol=pickle.HIGHEST_PROTOCOL)
    output.with_suffix(".tmp").replace(output)
    atomic(receipt, dict(status="PASS", coverage=len(rows), file=str(output), manifest_sha256=sha(output),
                         inputs_sha256=sha(source), fields=["ego_state", "time_us", "log_name", "scene_type"],
                         seconds=time.monotonic() - started))
    print(receipt, flush=True)


if __name__ == "__main__":
    main()

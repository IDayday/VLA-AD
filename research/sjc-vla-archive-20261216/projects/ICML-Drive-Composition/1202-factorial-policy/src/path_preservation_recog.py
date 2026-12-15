"""Extend the NAVTEST path audit to the accepted raw-front ReCogDrive run."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
from pathlib import Path
import pickle
from time import monotonic

import numpy as np

from path_preservation import (
    ARMS, CLOCK, COUNT, RECOG, ROOT, check_tokens, clock_bank, invariants,
    parse_tracks, pose_bank, qwen_inputs, read, save, scene_metrics, sha, snapshot,
)


def plan_inputs(raw, clock, clock_hash):
    user_frames = {}
    for shard, source in sorted(clock["sources"].items()):
        rows, _ = qwen_inputs(CLOCK, shard, (clock_hash, source))
        assert not (user_frames.keys() & rows.keys())
        user_frames.update({token: (r["twist"], r["observed_state"], r["log_id"]) for token, r in rows.items()})

    result = {}
    for source, digest in sorted(raw["predictions"].items()):
        payload = (ROOT / source).read_bytes()
        assert sha(payload) == digest
        for row in json.loads(payload):
            token = row["token"]
            assert token not in result
            twist, observed, log = user_frames[token]
            assert (row["log_name"], row["raw_path"], row["previous_token"], int(row["prior_us"]), int(row["current_us"])) == (
                log, observed["source"], observed["previous_token"], observed["previous_timestamp_us"],
                observed["anchor_timestamp_us"])
            a, b = (np.asarray(row[arm], dtype=float) for arm in ("il", "rl"))
            plans = {**pose_bank(a.copy(), b.copy(), twist), **clock_bank(a.copy(), b.copy(), twist)}
            result[token] = log, row["seed"], {name: plans[name] for name in ("bb", *ARMS)}
    assert set(result) == set(user_frames) and len(result) == COUNT
    return result


def track_shard(job):
    path, approved_hash = job
    meta = read(path)
    payload = path.with_suffix(".gz").read_bytes()
    assert meta["run_hash"] == approved_hash and sha(payload) == meta["sha256"]
    raw = pickle.loads(gzip.decompress(payload))
    tracks = parse_tracks(raw, "cell", ("bb", *ARMS))
    assert len(tracks) == meta["scenes"] * (1 + len(ARMS))
    rows = []
    for row in raw:
        if row["cell"] == "bb":
            token = row["token"]
            log, seed, plans = reconstruct[token]
            assert row["seed"] == seed
            rows.append(scene_metrics(token, log, plans, tracks))
    assert len(rows) == meta["scenes"]
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    invariants()
    start = monotonic()
    raw, raw_hash = snapshot(RECOG)
    clock, clock_hash = snapshot(CLOCK)
    assert raw["seed"] == 20261202
    assert all(sha(Path(path).read_bytes()) == digest for path, digest in raw["code"].items())
    common = {"score_binding": "nav-scoring.json", "observed_frame_index": "nav-queries.json"}
    for label, file in common.items():
        digest, = (digest for path, digest in clock["files_sha256"].items() if Path(path).name == file)
        assert raw[label] == digest
    global reconstruct
    reconstruct = plan_inputs(raw, clock, clock_hash)
    jobs = [(path, raw_hash) for path in sorted((RECOG / "raw").glob("*.pkl.json"))]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = [row for shard in pool.map(track_shard, jobs) for row in shard]
    check_tokens(RECOG, rows, ("bb", *ARMS))
    save("recog-raw", rows, {
        str(RECOG.relative_to(ROOT)): raw_hash,
        str(CLOCK.relative_to(ROOT)): clock_hash,
        str(Path(__file__).relative_to(ROOT)): sha(Path(__file__).read_bytes()),
        "submitted_plan_provenance": "Hash-verified raw-front per-token IL/RL predictions and the identical score-bound ego twist stored in the Qwen inputs. Exact older/current observation timestamps, source and preceding token were matched.",
    }, monotonic() - start)


if __name__ == "__main__":
    main()

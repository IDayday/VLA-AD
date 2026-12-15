"""Verify the portable velocity archive and executable clock against the original study inputs."""

import gzip
import json
import numpy as np

from score_il import (N_SCENES, ORIGINAL, REPLICATION, ROOT, atomic, digest, encode, refit_clock, retry)


def verify():
    folder = ORIGINAL / "results/projection/clock-v2-test"
    with np.load(REPLICATION / "qwen-navtest-velocity.npz", allow_pickle=False) as source:
        speed_rows = dict(zip(source["token"], source["velocity"], strict=True))
    with np.load(REPLICATION / "qwen-navtest-pairs.npz", allow_pickle=False) as source:
        reinforced = dict(zip(source["token"], source["reinforced"][:, :8], strict=True))
    observed = set()
    max_speed_error = 0.0
    max_trajectory_error = 0.0
    digests = {}
    for path in sorted((folder / "inputs").glob("*.jsonl.gz")):
        hashes = retry((folder / "raw" / path.name.replace(".jsonl.gz", ".json")).read_bytes)
        expected = json.loads(hashes)["input_sha256"]
        actual = digest(path)
        if expected != actual:
            raise ValueError(f"Original input shard has changed at {path}")
        digests[path.name] = actual
        for row in map(json.loads, gzip.decompress(retry(path.read_bytes)).splitlines()):
            anchor = row["token"]
            if anchor in observed or not np.array_equal(row["candidates"]["bb"], reinforced[anchor]):
                raise ValueError(f"Invalid anchor or native trajectory {anchor}")
            observed.add(anchor)
            source_speed = np.asarray(row["twist"][:2])
            max_speed_error = max(max_speed_error, np.max(abs(source_speed - speed_rows[anchor])))
            applied = refit_clock(reinforced[anchor], speed_rows[anchor])
            max_trajectory_error = max(max_trajectory_error, np.max(abs(applied - row["candidates"]["anchored"])))
    if len(observed) != N_SCENES or max_speed_error > 1e-12 or max_trajectory_error > 1e-12:
        raise ValueError(f"Velocity or timing inputs differ from original study: {max_speed_error=} {max_trajectory_error=}")
    return dict(status="accepted", verified_scenes=len(observed), matched_velocity_max_abs_error_mps=float(max_speed_error),
                original_reinforced_clock_max_abs_pose_error=float(max_trajectory_error),
                original_observed_twist_source="Matched ego_dynamic_state[:2] in the original Qwen-Drive raw-frame logs",
                original_project=str(folder), verified_original_input_shards=digests)


if __name__ == "__main__":
    print('Verifying full source archive', flush=True)
    receipt = verify()
    atomic(ROOT / "results" / "input-validation.json", encode(receipt))
    print({k: v for k, v in receipt.items() if k != "verified_original_input_shards"}, flush=True)

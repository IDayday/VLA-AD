"""Freeze fresh native decodes on NAVSIM v1.1 anchors, with recording groups kept intact."""

import argparse
from collections import defaultdict
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
import pickle

from archive_audit import PILOT, ROOT, drive, fingerprint, read_json, write_json


BATCH = ROOT.parents[1] / "Qwen-Drive/1126-batch1-baseline/resources"
OLD_BOARD = PILOT / "inputs/qwen-navtest-lockbox.json"
SALT = "icml27-native-qwen-navtest-new-decodes-20261201"
SIZES = {"engineering": 32, "locked": 504}


def order(role, kind, value):
    return sha256(f"{SALT}/{role}/{kind}/{value}".encode()).digest()


@lru_cache(maxsize=8)
def frames(path):
    with Path(path).open("rb") as handle:
        return pickle.load(handle)


def freeze(output):
    all_queries, scoring = BATCH / "nav-queries.json", BATCH / "nav-scoring.json"
    queries = read_json(all_queries)
    scoring_by_split = read_json(scoring)
    old = read_json(OLD_BOARD)
    excluded_tokens = {c["query"]["token"] for c in old["cases"]}
    excluded_scenes = {c["scene"] for c in old["cases"]}
    groups = defaultdict(list)
    for score in scoring_by_split["TEST"]:
        q = queries[score["query"]]
        if "TEST" not in q["splits"] or score["log_name"] != q["log_name"] or score["token"] != q["token"]:
            raise ValueError("Official scoring binding does not match NAVTEST")
        if q["token"] not in excluded_tokens:
            groups[drive(q["log_name"])].append((score["query"], q, score))
    fit_drives = {drive(row["log_name"]) for split in ("TRAIN", "TUNE") for row in scoring_by_split[split]}
    if fit_drives & groups.keys():
        raise ValueError("Published NAVTEST overlaps source fitting recordings")
    drives = sorted(groups, key=lambda name: order("partition", "recording", name))
    if len(drives) != 44:
        raise ValueError(f"Expected 44 NAVTEST drives, got {len(drives)}")
    partitions = {"engineering": drives[:8], "locked": drives[8:]}
    assert len(set(partitions["engineering"]) & set(partitions["locked"])) == 0
    used_scenes = set(excluded_scenes)
    for role, members in partitions.items():
        remaining = {}
        for r in members:
            ordered = sorted(groups[r], key=lambda row: (order(role, "anchor", row[1]["token"]), row[1]["token"]))
            remaining[r] = iter(ordered)
        selected = []
        while len(selected) < SIZES[role]:
            n_before = len(selected)
            for recording in members:
                for query_id, q, score in remaining[recording]:
                    history = frames(q["raw_path"])[q["frame_index"] - 3:q["frame_index"] + 1]
                    if len(history) != 4 or history[-1]["token"] != q["token"]:
                        raise ValueError(f"Official query anchor mismatch {q['token']}")
                    scene = history[-1]["scene_token"]
                    if scene in used_scenes or not Path(score["cache_v1"]).is_file():
                        continue
                    files = [Path(q["sensor_root"]) / frame["cams"][view]["data_path"]
                             for view in ("CAM_F0", "CAM_L0", "CAM_R0") for frame in history]
                    if not all(path.is_file() for path in files):
                        continue
                    used_scenes.add(scene)
                    selected.append({"token": q["token"], "session": recording, "scene": scene,
                                     "query_id": query_id, "query": q, "scoring": score,
                                     "history_frame_tokens": [row["token"] for row in history]})
                    break
                if len(selected) == SIZES[role]:
                    break
            if n_before == len(selected):
                raise RuntimeError(f"Could only freeze {len(selected)}/{SIZES[role]} {role}")
        manifest = {"role": role, "dataset": "NAVSIM v1.1 NAVTEST",
                    "novelty": "fresh scene anchors outside old 128 source scenes and fresh decoding; known published recordings",
                    "salt": SALT, "expected_scenes": SIZES[role], "sessions": members,
                    "excluded_previous_scenes": len(excluded_scenes),
                    "source_binding": [fingerprint(p) for p in (all_queries, scoring, OLD_BOARD, Path(__file__))],
                    "cases": selected}
        path = output / f"{role}.json"
        if path.is_file() and read_json(path) != manifest:
            raise ValueError(f"Frozen manifest would change: {path}")
        write_json(path, manifest)
        print(f"froze NAVTEST {role}: {len(selected)} scenes and {len(members)} complete recordings", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, default=ROOT / "inputs/native/navtest-fresh")
    args = cli.parse_args()
    freeze(args.output)

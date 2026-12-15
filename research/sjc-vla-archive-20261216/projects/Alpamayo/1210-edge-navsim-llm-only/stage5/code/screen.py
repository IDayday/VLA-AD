"""Screen the bound NAVSIM cohorts and the full, locally extracted SimScale histories."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from datetime import datetime, timezone
from functools import partial
from hashlib import sha256
import errno
import json
import math
import os
from pathlib import Path
import pickle
import re
import time


STAGE = Path(__file__).resolve().parents[1]
PROJECT = STAGE.parents[1]
BATCH4 = PROJECT / "1127-batch4-edge-navsim-posttraining"
NAV_INDEX = BATCH4 / "work/index"
BINDING = PROJECT.parent / "ReCogDrive/1102-navsim_v2_epdms_evaluation/resources/DATA.json"
SIM_ROOT = Path("/mnt/data/simscale/dataset")
CAMERAS = ("CAM_L0", "CAM_F0", "CAM_R0", "CAM_L2", "CAM_R2")
NAV_CAMERAS = (*CAMERAS, "CAM_L1", "CAM_R1")
DUPLICATE_CANDIDATE = re.compile(r"(?P<log>.+)-(?P<parent>[0-9a-f]{16})-(?P<variant>\d+)$")
TRANSIENT = {errno.ESTALE, errno.EIO, errno.ETIMEDOUT, errno.EAGAIN}


def retry(function, *args):
    for attempt in range(4):
        try:
            return function(*args)
        except OSError as error:
            if error.errno not in TRANSIENT or attempt == 3:
                raise
            time.sleep(0.05 * 2**attempt)


def read(path):
    return json.loads(retry(path.read_bytes))


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(f".{os.getpid()}.tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n")
    temp.replace(path)


def digest(path):
    return sha256(retry(path.read_bytes)).hexdigest()


def frames_at(path):
    return pickle.loads(retry(Path(path).read_bytes))


def valid_pose(frame):
    translation = frame["ego2global_translation"]
    rotation = frame["ego2global_rotation"]
    return (len(translation) == 3 and len(rotation) == 4
            and all(map(math.isfinite, (*translation, *rotation))) and any(rotation))


def linked(a, b):
    return (a["sample_next"] == b["token"] and b["sample_prev"] == a["token"]
            and 400_000 < b["timestamp"] - a["timestamp"] < 600_000)


def end_for_four_seconds(frames, current):
    """Return the first real frame bracketing 4.0 s, with no broken links."""
    t0 = frames[current]["timestamp"]
    for end in range(current + 1, len(frames)):
        if not linked(frames[end - 1], frames[end]) or not valid_pose(frames[end]):
            return None
        if frames[end]["timestamp"] - t0 >= 4_000_000:
            return end
    return None


def usable_history(frames, current):
    if current < 3 or current >= len(frames):
        return False
    history = frames[current - 3:current + 1]
    command = history[-1]["driving_command"]
    return (all(valid_pose(frame) for frame in history)
            and all(linked(a, b) for a, b in zip(history, history[1:]))
            and len(command) == 4 and set(command) <= {0, 1} and sum(command) == 1)


def names_at(directory):
    try:
        with os.scandir(directory) as stream:
            return {entry.name for entry in stream if entry.is_file() and entry.name.endswith(".jpg")}
    except FileNotFoundError:
        return set()


def images_present(root, frames, cameras, inventory=None):
    inventory = {} if inventory is None else inventory
    for frame in frames:
        for camera in cameras:
            view = frame["cams"].get(camera)
            if view is None:
                return False
            relative = Path(view["data_path"])
            if relative.is_absolute() or ".." in relative.parts:
                return False
            parent = root / relative.parent
            if parent not in inventory:
                inventory[parent] = retry(names_at, parent)
            if relative.name not in inventory[parent]:
                return False
    return True


def recover_nav(items):
    path, entries = items
    frames = frames_at(path)
    inventory = {}
    result = []
    for split, row in entries:
        index = row["frame_index"]
        token = row["token"]
        if frames[index]["token"] != token:
            raise ValueError(f"Bound NAVSIM identity has changed for {token}")
        if not usable_history(frames, index):
            result.append((split, token, "history_or_navigation", None))
            continue
        last = end_for_four_seconds(frames, index)
        if last is None:
            result.append((split, token, "future_below_4s_or_discontinuous", None))
        elif not images_present(Path(row["sensor_root"]), frames[index - 3:index + 1], NAV_CAMERAS, inventory):
            result.append((split, token, "missing_history_images", None))
        else:
            result.append((split, token, "valid_4s", [split, token, path, row["sensor_root"], index, last]))
    return result


def navsim(binding, output, workers):
    old = read(NAV_INDEX / "summary.json")
    if digest(BINDING) != old["source_sha256"]:
        raise ValueError("The old accepted NAVSIM index is bound to a different candidate set")
    accepted = {}
    remaining = {}
    exclusions = {(split, token) for split, token, _ in read(NAV_INDEX / "exclusions.json")}
    groups = defaultdict(list)
    for split in ("TRAIN", "TUNE"):
        path = NAV_INDEX / f"{split}.json"
        if digest(path) != old["sha256"][split]:
            raise ValueError(f"Changed accepted NAVSIM manifest: {split}")
        rows = {r["token"]: r for i in binding["indices"][split] for r in [binding["rows"][i]]}
        accepted[split] = read(path)
        found = set()
        for token, log, index in accepted[split]:
            original = rows[token]
            if (log, index) != (original["log_name"], original["frame_index"]) or token in found:
                raise ValueError(f"Unexpected accepted NAVSIM identity {split} / {token}")
            found.add(token)
        remaining[split] = set(rows) - found
        if remaining[split] != {token for group, token in exclusions if group == split}:
            raise ValueError(f"Accepted and excluded NAVSIM indexes do not partition {split}")
        for token in sorted(remaining[split]):
            item = rows[token]
            groups[item["raw_path"]].append((split, item))

    recovered, rejected = [], []
    counts = {split: Counter(candidates=len(accepted[split]) + len(remaining[split]),
                             valid_6p4s=len(accepted[split])) for split in accepted}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for rows in pool.map(recover_nav, sorted(groups.items())):
            for split, token, reason, row in rows:
                counts[split][reason] += 1
                (recovered if row else rejected).append(row or [split, token, reason])
    write(output / "navsim-4s.json", recovered)
    write(output / "navsim-excluded.json", rejected)
    for split, row in counts.items():
        row["selected"] = row["valid_6p4s"] + row["valid_4s"]
        row["excluded"] = row["candidates"] - row["selected"]
        if row["excluded"] != sum(1 for item in rejected if item[0] == split):
            raise ValueError(f"NAVSIM coverage mismatch for {split}")
    summary = dict(status="PASS", by_split=counts, bound_sha256=old["source_sha256"],
                   old_full_index_sha256=old["sha256"],
                   recovered_sha256=digest(output / "navsim-4s.json"))
    write(output / "navsim-summary.json", summary)
    print(json.dumps(summary), flush=True)


def sim_case(root, task):
    name, child, source, source_log = task
    try:
        frames = frames_at(source)
    except FileNotFoundError:
        return child, "missing_pkl", None
    except (pickle.UnpicklingError, EOFError):
        return child, "invalid_pkl", None
    try:
        if (len(frames) < 4 or frames[3]["log_token"] != child
                or frames[3]["log_name"] != Path(source).stem):
            return child, "synthetic_identity", None
        if not usable_history(frames, 3):
            return child, "history_or_navigation", None
        end = end_for_four_seconds(frames, 3)
        if end is None:
            return child, "future_below_4s_or_discontinuous", None
        image_root = root / "sensor_blobs" / name
        if not images_present(image_root, frames[:4], CAMERAS):
            return child, "missing_history_images", None
        identity = sha256()
        for frame in frames[:end + 1]:
            identity.update(repr((int(frame["timestamp"]), tuple(frame["ego2global_translation"]),
                                  tuple(frame["ego2global_rotation"]))).encode())
        identity.update(repr(tuple(frames[3]["driving_command"])).encode())
        for frame in frames[:4]:
            identity.update(repr([(cam, *(frame["cams"][cam][key] for key in
                ("data_path", "cam_intrinsic", "sensor2lidar_rotation", "distortion"))) for cam in CAMERAS]).encode())
    except (KeyError, ValueError, TypeError, IndexError):
        return child, "invalid_metadata", None
    return child, "valid_4s", [name, child, Path(source).name, source_log, end, identity.hexdigest()]


def sim_batch(root, workers, tasks):
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(partial(sim_case, root), tasks))


def sim_partition(root, name, parent_map, held_logs, held_sessions, output, processes, workers):
    manifest, = sorted((root / "manifests" / name).glob("*_hist.json"))
    bins = list(read(manifest).values())
    children = sorted({child for group in bins for child in group})
    counts = Counter(candidates=len(children), repeated_manifest_entries=sum(map(len, bins)) - len(children))
    files = {}
    for path in retry(lambda: list((root / "navsim_logs" / name).iterdir())):
        match = DUPLICATE_CANDIDATE.fullmatch(path.stem) if path.suffix == ".pkl" else None
        if match:
            key = f"{match['parent']}-{match['variant']}"
            if key in files:
                raise ValueError(f"Duplicate child log in {name}: {key}")
            files[key] = (path, match["log"])
    tasks, rejected = [], []
    for child in children:
        parent = child.split("-")[0]
        source = parent_map.get(parent)
        findings = files.get(child)
        log = findings[1] if findings else None
        if log in held_logs or (source and (source["log_name"] in held_logs or source["session"] in held_sessions)):
            reason = "navtest_parent"
        elif not source:
            reason = "unverified_parent"
        elif not findings:
            reason = "missing_pkl"
        elif log != source["log_name"]:
            reason = "parent_log_mismatch"
        else:
            tasks.append((name, child, str(findings[0]), log))
            continue
        counts[reason] += 1
        rejected.append([child, reason])

    # Receipts are partition-local, permitting an interrupted census to resume safely.
    valid = []
    print(json.dumps(dict(partition=name, pending_checks=len(tasks), preliminary=dict(counts))), flush=True)
    with ProcessPoolExecutor(max_workers=processes) as pool:
        for start in range(0, len(tasks), 2048):
            group = tasks[start:start + 2048]
            scratch = output / "shards" / name / f"{start:06}.json"
            if scratch.is_file():
                rows = read(scratch)
                if [row[0] for row in rows] != [task[1] for task in group]:
                    raise ValueError(f"SimScale source changed for {scratch}")
            else:
                batches = [group[i:i + 96] for i in range(0, len(group), 96)]
                rows = [row for batch in pool.map(partial(sim_batch, root, workers), batches) for row in batch]
                write(scratch, rows)
            for child, reason, row in rows:
                counts[reason] += 1
                if row:
                    valid.append(row)
                else:
                    rejected.append([child, reason])
            print(f"{name} {min(start + len(group), len(tasks))}/{len(tasks)} validated", flush=True)
    if len(valid) + len(rejected) != len(children):
        raise ValueError(f"Produce one disposition per SimScale child in {name}")
    write(output / "shards" / f"{name}-excluded.json", rejected)
    return valid, counts, digest(manifest)


def byte_identity(root, row):
    name, _, log, _, _, _ = row
    frames = frames_at(root / "navsim_logs" / name / log)
    result = sha256()
    for frame in frames[:4]:
        for cam in CAMERAS:
            path = root / "sensor_blobs" / name / frame["cams"][cam]["data_path"]
            result.update(sha256(retry(path.read_bytes)).digest())
    return result.hexdigest()


def simscale(binding, root, output, processes, workers, smoke):
    parents = {r["token"]: r for r in binding["rows"]}
    if len(parents) != len(binding["rows"]):
        raise ValueError("NAVSIM binding has duplicate parent tokens")
    held = [binding["rows"][i] for i in binding["indices"]["TEST"]]
    held_logs = {r["log_name"] for r in held}
    held_sessions = {r["session"] for r in held}
    # Include the raw test logs so parents outside the sampled TEST windows stay excluded.
    test_dirs = {Path(r["raw_path"]).parent for r in held}
    held_logs.update(p.stem for folder in test_dirs for p in folder.glob("*.pkl"))
    counts, checksums, accepted = {}, {}, []
    contract = dict(navsim_sha256=digest(BINDING), screening_sha256=digest(Path(__file__)),
                    sim_root=str(root))
    contract_path = output / "screening-contract.json"
    if contract_path.exists() and read(contract_path) != contract:
        raise ValueError("Resume requires the same screening script and data binding; choose a fresh output path")
    write(contract_path, contract)
    families = ("pdm", "recovery")
    for family in families:
        for round_id in range(1 if smoke else 5):
            name = f"synthetic_reaction_{family}_v1.0-{round_id}"
            rows, counts[name], checksums[name] = sim_partition(
                root, name, parents, held_logs, held_sessions, output, processes, workers)
            accepted.extend(rows)
    by_identity = defaultdict(list)
    for row in accepted:
        by_identity[row[-1]].append(row)
    duplicates = []
    roster = []
    for rows in by_identity.values():
        if len(rows) == 1:
            roster.append(rows[0][:-1])
            continue
        seen = {}
        for row in rows:
            identity = byte_identity(root, row)
            if identity in seen:
                duplicates.append([row[:2], seen[identity]])
                counts[row[0]]["exact_duplicate"] += 1
            else:
                seen[identity] = row[:2]
                roster.append(row[:-1])
    roster.sort()
    if any(row[3] in held_logs or parents[row[1].split("-")[0]]["session"] in held_sessions for row in roster):
        raise ValueError("A SimScale training parent overlaps NAVTEST")
    write(output / "simscale-4s.json", roster)
    write(output / "simscale-duplicates.json", duplicates)
    by_family = {}
    for family in families:
        total = Counter()
        for name, values in counts.items():
            if f"reaction_{family}_" in name:
                total.update(values)
        total["selected"] = total["valid_4s"] - total["exact_duplicate"]
        total["excluded"] = total["candidates"] - total["selected"]
        by_family[family] = total
    summary = dict(status="PASS", source=str(root), by_family=by_family, partitions=counts,
                   manifest_sha256=checksums, navtest_log_count=len(held_logs),
                   navtest_parent_overlap=0, roster_sha256=digest(output / "simscale-4s.json"))
    write(output / "simscale-summary.json", summary)
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", choices=("navsim", "simscale"))
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--processes", type=int, default=6)
    parser.add_argument("--output", type=Path, default=STAGE / "data")
    parser.add_argument("--sim-root", type=Path, default=SIM_ROOT)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    started = datetime.now(timezone.utc).isoformat()
    print(f"Screening {args.source} since {started}", flush=True)
    if args.source == "navsim":
        navsim(read(BINDING), args.output, args.workers)
    else:
        simscale(read(BINDING), args.sim_root, args.output, args.processes, args.workers, args.smoke)

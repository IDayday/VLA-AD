"""Index nuPlan camera tar shards and extract just the audited decision-window exposures."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
import hashlib
import json
from pathlib import Path, PurePosixPath
import sqlite3
import tarfile

from archive_audit import ROOT, fingerprint, read_json, write_json


MEDIA = Path("/mnt/data/nuplan/nuplan_data")
INDEX = ROOT / "inputs/native/nuplan-camera-index"
IMAGES = ROOT / "inputs/native/nuplan-images"
CAMERAS = ("CAM_F0", "CAM_L0", "CAM_R0")
SLOTS = (-1_500_000, -1_000_000, -500_000, 0)
MAX_LAG_US = 115_000
TAR_BLOCK = 512


def index_part(path):
    """Map log/channel directories to seek positions without reading large image payloads."""
    result = INDEX / f"{path.name}.json"
    stat = path.stat()
    identity = dict(path=str(path), bytes=stat.st_size, mtime_ns=stat.st_mtime_ns)
    if result.exists():
        if read_json(result)["archive"] != identity:
            raise RuntimeError(f"Changed archive {path}")
        return result.name
    entries = {}
    count = 0
    with tarfile.open(path, mode="r:") as source:
        for member in source:
            parts = PurePosixPath(member.name).parts
            if member.isdir() and len(parts) == 3 and parts[2] in CAMERAS:
                name = f"{parts[1]}/{parts[2]}"
                if name in entries:
                    raise ValueError(f"Repeated channel directory {name} in {path}")
                entries[name] = member.offset_data
            source.members.clear()
            count += 1
    if not entries or count < 10_000:
        raise ValueError(f"Unexpected archive contents in {path}")
    write_json(result, {"archive": identity, "tar_entries": count, "channel_data_offsets": entries})
    print(f"indexed {path.name} {count} entries {len(entries)} channels", flush=True)
    return result.name


def camera_index(workers):
    paths = sorted(MEDIA.glob("nuplan-v1.1_test_camera_*.zip"))
    if len(paths) != 12:
        raise ValueError(f"Expected 12 camera parts, got {len(paths)}")
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(index_part, paths))


def connection(path):
    conn = sqlite3.connect(f"{Path(path).as_uri()}?mode=ro&immutable=1", uri=True)
    conn.row_factory = sqlite3.Row
    return conn


def exposures(db, token, timestamp):
    with closing(connection(db)) as conn:
        row = conn.execute("SELECT timestamp FROM lidar_pc WHERE token=?", (bytes.fromhex(token),)).fetchone()
        if row is None or row["timestamp"] != timestamp:
            raise ValueError(f"Invalid DB anchor identity for {token}")
        camera_rows = conn.execute("""
            SELECT c.channel, i.filename_jpg, i.timestamp, i.token FROM image i
            JOIN camera c ON i.camera_token=c.token
            WHERE i.timestamp BETWEEN ? AND ?
            ORDER BY i.timestamp DESC, i.token
            """, (timestamp + SLOTS[0] - MAX_LAG_US, timestamp)).fetchall()
    result = {}
    for camera in CAMERAS:
        result[camera] = []
        for offset in SLOTS:
            slot = timestamp + offset
            winner = next((r for r in camera_rows if r["channel"] == camera and
                           slot - MAX_LAG_US <= r["timestamp"] <= slot), None)
            if winner is None:
                raise ValueError(f"No causal exposure {token}/{camera}/{offset}")
            name = PurePosixPath(winner["filename_jpg"])
            if name.parts[:2] != (Path(db).stem, camera) or len(name.parts) != 3 or name.suffix != ".jpg":
                raise ValueError(f"Invalid DB image key {name}")
            result[camera].append({"relative_path": str(name), "exposure_us": winner["timestamp"],
                                   "slot_us": slot, "sample_token": winner["token"].hex()})
        if len({row["sample_token"] for row in result[camera]}) != 4:
            raise ValueError(f"Repeated exposure for {token}/{camera}")
    return result


def index_records():
    indexed = {}
    for path in sorted(INDEX.glob("*.zip.json")):
        record = read_json(path)
        for channel, offset in record["channel_data_offsets"].items():
            if channel in indexed:
                raise ValueError(f"Multiple archives claim {channel}")
            indexed[channel] = (record["archive"], offset)
    return indexed


def find_images(archive, start, desired):
    """Read requested JPEG bytes from a single log/channel directory."""
    remaining = set(desired)
    found = {}
    path = Path(archive["path"])
    stat = path.stat()
    if (stat.st_size, stat.st_mtime_ns) != (archive["bytes"], archive["mtime_ns"]):
        raise ValueError(f"Media has changed since indexing {path}")
    folder, = {str(PurePosixPath(name).parent) for name in desired}
    with path.open("rb") as handle:
        offset = start
        while remaining:
            handle.seek(offset)
            header = handle.read(TAR_BLOCK)
            try:
                member = tarfile.TarInfo.frombuf(header, "utf-8", "strict")
            except tarfile.EOFHeaderError:
                break
            parts = PurePosixPath(member.name).parts
            key = str(PurePosixPath(*parts[1:]))
            if str(PurePosixPath(key).parent) != folder:
                break
            if key in remaining:
                data = handle.read(member.size)
                if not member.isreg() or len(data) != member.size or not data.startswith(b"\xff\xd8\xff"):
                    raise ValueError(f"Unreadable JPEG in archive: {member.name}")
                found[key] = {"data": data, "offset": offset + TAR_BLOCK, "bytes": member.size, "archive": str(path)}
                remaining.remove(key)
            offset += TAR_BLOCK + (member.size + TAR_BLOCK - 1) // TAR_BLOCK * TAR_BLOCK
    if remaining:
        raise FileNotFoundError(f"Missing {sorted(remaining)} in {path}")
    return found


def extract(manifest, output):
    source = read_json(manifest)
    indexed = index_records()
    rows = {}
    grouped = {}
    for case in source["scenarios"]:
        token = case["token"]
        observations = exposures(case["db"], token, case["timestamp_us"])
        rows[token] = observations
        for slots in observations.values():
            folder = str(PurePosixPath(slots[0]["relative_path"]).parent)
            grouped.setdefault(folder, set()).update(r["relative_path"] for r in slots)
    absent = sorted(grouped.keys() - indexed.keys())
    if absent:
        raise ValueError(f"{len(absent)}/{len(grouped)} log/channel directories absent from index: {absent[:4]}")
    receipts = {}
    for folder, desired in sorted(grouped.items()):
        for key, record in find_images(*indexed[folder], desired).items():
            data = record.pop("data")
            target = IMAGES / key
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists() and target.read_bytes() != data:
                raise ValueError(f"Cached camera bytes differ for {key}")
            if not target.exists():
                from build_candidate_bank import atomic
                with atomic(target) as temporary:
                    temporary.write_bytes(data)
            receipts[key] = {**record, "sha256": hashlib.sha256(data).hexdigest(), "local_path": str(target)}
    payload = {"manifest": fingerprint(manifest), "slots_us": list(SLOTS), "max_causal_lag_us": MAX_LAG_US,
               "scenarios": rows, "exposures": receipts}
    write_json(output, payload)
    print(f"prepared {len(rows)} real input cases, {len(receipts)} exposures", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="op", required=True)
    sub.add_parser("index").add_argument("--workers", type=int, default=8)
    command = sub.add_parser("extract")
    command.add_argument("manifest", type=Path)
    command.add_argument("output", type=Path)
    args = cli.parse_args()
    if args.op == "index":
        camera_index(args.workers)
    else:
        extract(args.manifest, args.output)

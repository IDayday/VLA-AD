"""Verify the DA-WAM v1 release and pack train labels in DriveSuprim token order."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path, PurePosixPath
import tarfile
from time import monotonic

import numpy as np

from score_navsim import BINDING, COUNT, TASK
from score_pack import DRIVESUPRIM_VOCAB_SHA256, SPLITS, digest, encode, read, write_array, write_bytes


RELEASE = TASK / "manifests/score-dawam-release.json"
RELEASE_HASH = "b02e79460c5aefef9240338886713b38790538ec77359560cff0bf9a5a33df69"
ARCHIVE_HASH = "2b9f1bc7977317ccadc1335a818afd99b0ca4ee662ca641643abc4f9d04ce9ef"
ROOT = "anchors_scores_v1_full_fp16"
HEADS = ("noc", "dac", "ep", "ttc", "comfort", "final")
METRICS = ("no_at_fault_collisions", "drivable_area_compliance", "ego_progress",
           "time_to_collision_within_bound", "comfort", "score")
SHAPE = (8192, len(HEADS))
ROW_BYTES = 98432
DATA_NAME = "metric_cache.pkl.npy"
MANIFEST_NAME = "cache_manifest.json"
INDEX_NAME = "files.jsonl"
STREAM_BLOCK = 2**20


class HashingReader:
    def __init__(self, stream):
        self.stream = stream
        self.digest = sha256()
        self.bytes = 0

    def read(self, count):
        data = self.stream.read(count)
        self.bytes += len(data)
        self.digest.update(data)
        return data


def source_meta(release):
    return release["anchor_sha256"], release["score_shape"], release["score_head_order"], release["score_dtype"]


def contract(binding_data):
    binding = json.loads(binding_data)
    locations = {}
    counts = {}
    tokens = []
    for split in SPLITS:
        cohort = sorted(binding[split], key=lambda row: row["token"])
        if len(cohort) != COUNT[split]:
            raise ValueError(f"Unexpected binding size for {split}")
        counts[split] = len(cohort)
        for index, row in enumerate(cohort):
            token = row["token"]
            if token in locations or len(token) != 16:
                raise ValueError(f"Invalid or duplicate TRAIN/TUNE token {token}")
            locations[token] = (split, index, row["log_name"])
            tokens.append(token)
    if set(locations) & {row["token"] for split in ("TEST", "NAVHARD") for row in binding[split]}:
        raise ValueError("Training index overlaps a test benchmark")
    return counts, np.asarray(tokens, dtype="U16"), locations


def unpack_member(member, archive, locations):
    path = PurePosixPath(member.name)
    if path.is_absolute() or not path.parts or path.parts[0] != ROOT or ".." in path.parts:
        raise ValueError(f"Unexpected member path {member.name}")
    if member.isdir():
        return None
    if not member.isfile():
        raise ValueError(f"Unexpected tar member type {member.name}")
    if len(path.parts) == 2 and path.name in {MANIFEST_NAME, INDEX_NAME}:
        if member.size > 100 * 2**20:
            raise ValueError(f"Unexpected metadata size {member.name}")
        payload = archive.extractfile(member).read()
        if len(payload) != member.size:
            raise ValueError(f"Incomplete metadata {member.name}")
        return path.name, payload
    if len(path.parts) != 5 or path.parts[2] != "unknown" or path.name != DATA_NAME or member.size != ROW_BYTES:
        raise ValueError(f"Unexpected score member {member.name}, {member.size} bytes")
    token = path.parts[3]
    split, index, log = locations[token]
    if path.parts[1] != log:
        raise ValueError(f"Archive log differs from frozen index for {token}")
    data = archive.extractfile(member).read()
    if len(data) != ROW_BYTES:
        raise ValueError(f"Incomplete payload for {member.name}")
    values = np.load(BytesIO(data), allow_pickle=False)
    if values.shape != SHAPE or values.dtype != np.float16:
        raise ValueError(f"Unexpected score shape or dtype in {member.name}")
    # IEEE half encodes finite nonnegative values up to 1 with bit patterns <= 0x3c00.
    # Allow a signed zero as well.
    if values.view(np.uint16).max() > 0x3C00 and not np.all((0 <= values) & (values <= 1)):
        raise ValueError(f"Nonfinite or out-of-range scores in {member.name}")
    relative = str(PurePosixPath(*path.parts[1:]))
    return token, (split, index, values, relative, sha256(data).hexdigest())


def verify_metadata(seen, metadata, release):
    manifest_data = metadata[MANIFEST_NAME]
    index_data = metadata[INDEX_NAME]
    manifest = json.loads(manifest_data)
    if (manifest["anchor"]["sha256"], manifest["score_shape"], manifest["score_head_order"], manifest["score_dtype"]) != source_meta(release):
        raise ValueError("Embedded manifest does not match the verified release schema")
    if manifest["signature"] != release["cache_signature"] or manifest["scene_count"] != len(seen):
        raise ValueError("Embedded manifest has incorrect signature or scene coverage")
    if sha256(index_data).hexdigest() != manifest["file_index_sha256"]:
        raise ValueError("Embedded file index hash mismatch")
    indexed = set()
    for line in index_data.splitlines():
        data = json.loads(line)
        token = data["token"]
        if token in indexed or seen.get(token) != (data["path"], data["sha256"]) or data["bytes"] != ROW_BYTES:
            raise ValueError(f"Release index disagrees with tar member for {token}")
        indexed.add(token)
    if indexed != seen.keys():
        raise ValueError("Release index does not cover every member")


def unpack(source, destinations, locations, release):
    """Stream once, matching every source array against the official file index."""
    if source.stat().st_size != release["archive_bytes"]:
        raise ValueError(f"Archive is incomplete or has a different size: {source}")
    seen = {}
    metadata = {}
    with source.open("rb") as stream:
        reader = HashingReader(stream)
        with tarfile.open(fileobj=reader, mode="r|gz", bufsize=STREAM_BLOCK) as archive:
            for member in archive:
                parsed = unpack_member(member, archive, locations)
                if parsed is None:
                    continue
                name, data = parsed
                if name in {MANIFEST_NAME, INDEX_NAME}:
                    if name in metadata:
                        raise ValueError(f"Duplicate metadata member {member.name}")
                    metadata[name] = data
                    continue
                if name in seen:
                    raise ValueError(f"Duplicate source token {name}")
                split, index, values, relative, member_sha = data
                np.copyto(destinations[split][index], values, casting="no")
                seen[name] = (relative, member_sha)
                if len(seen) % 10000 == 0:
                    print(f"Read {len(seen)}/{len(locations)} released score rows", flush=True)
        while reader.read(STREAM_BLOCK):
            pass
    if reader.bytes != release["archive_bytes"] or reader.digest.hexdigest() != release["archive_sha256"]:
        raise ValueError("Compressed archive SHA256 or size differs from release")
    if seen.keys() != locations.keys() or len(seen) != release["scene_count"]:
        raise ValueError(f"Train-only token coverage failed, saw {len(seen)}/{len(locations)} unique tokens")
    if len(seen) * ROW_BYTES != release["array_bytes"]:
        raise ValueError("Score payload total size differs from release")
    verify_metadata(seen, metadata, release)
    return metadata


def pack(args):
    begin = monotonic()
    output = args.output.resolve()
    source = args.archive.resolve()
    if not output.is_relative_to(TASK) or output == TASK:
        raise ValueError("Use an output directory within this task")
    release_data = read(RELEASE)
    release = json.loads(release_data)
    if sha256(release_data).hexdigest() != RELEASE_HASH or release["archive_sha256"] != ARCHIVE_HASH:
        raise ValueError("Unexpected DA-WAM release identity")
    if source_meta(release) != (DRIVESUPRIM_VOCAB_SHA256, list(SHAPE), list(HEADS), "float16"):
        raise ValueError("Unexpected DA-WAM source vocabulary or schema")
    binding_data = read(BINDING)
    counts, tokens, locations = contract(binding_data)
    if len(tokens) != release["scene_count"]:
        raise ValueError("Workspace train cohort and published release use different scene counts")
    if source.stat().st_size != release["archive_bytes"]:
        raise ValueError(f"Archive is incomplete or has a different size: {source}")
    if args.v2_index is not None and not np.array_equal(np.load(args.v2_index, allow_pickle=False), tokens):
        raise ValueError("DA-WAM packaging and DriveSuprim use different token order")
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".pack.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        done = output / "complete.json"
        if done.exists():
            PackedDawamV1(output)
            print(f"Pack already complete: {done}", flush=True)
            return
        partial_paths = {split: output / f".{split}.pending.npy" for split in SPLITS}
        arrays = {split: np.lib.format.open_memmap(path, mode="w+", dtype=np.float16,
                                                  shape=(counts[split], *SHAPE)) for split, path in partial_paths.items()}
        metadata = unpack(source, arrays, locations, release)
        for array in arrays.values():
            array.flush()
        del array, arrays
        for split, path in partial_paths.items():
            path.replace(output / f"{split}.npy")
        write_array(output / "tokens.npy", tokens)
        for name, payload in metadata.items():
            write_bytes(output / name, payload)
        files = ["tokens.npy", MANIFEST_NAME, INDEX_NAME, *(f"{split}.npy" for split in SPLITS)]
        with ThreadPoolExecutor(max_workers=2) as executor:
            hashes = dict(zip(files, executor.map(digest, (output / name for name in files)), strict=True))
        summary = {"status": "complete", "source": "DA-WAM published NAVSIM v1 training targets",
                   "archive_sha256": ARCHIVE_HASH, "archive_bytes": release["archive_bytes"], "release_sha256": RELEASE_HASH,
                   "vocabulary_sha256": DRIVESUPRIM_VOCAB_SHA256, "binding_sha256": sha256(binding_data).hexdigest(),
                   "packer_sha256": digest(Path(__file__)), "split_rows": counts, "verified_source_files": len(tokens),
                   "metric_names": list(METRICS), "release_head_order": list(HEADS), "files_sha256": hashes,
                   "v2_index_sha256": digest(args.v2_index) if args.v2_index is not None else None,
                   "elapsed_s": monotonic() - begin}
        write_bytes(done, encode(summary))
        print(json.dumps(summary, indent=2), flush=True)


class PackedDawamV1:
    """Read verified DA-WAM v1 components and donor scalar by token and action index."""

    metric_names = METRICS

    def __init__(self, path):
        root = Path(path)
        done = root / "complete.json"
        if not done.is_file():
            raise ValueError(f"DA-WAM labels are not ready: {done}")
        self.receipt = json.loads(read(done))
        self.split_rows = self.receipt["split_rows"]
        if (self.receipt["status"], self.receipt["archive_sha256"], self.receipt["vocabulary_sha256"], self.split_rows) != (
            "complete", ARCHIVE_HASH, DRIVESUPRIM_VOCAB_SHA256, {split: COUNT[split] for split in SPLITS}
        ):
            raise ValueError("Unexpected DA-WAM pack identity")
        token_path = root / "tokens.npy"
        if digest(token_path) != self.receipt["files_sha256"]["tokens.npy"]:
            raise ValueError("DA-WAM index hash mismatch")
        self.tokens = np.load(token_path, mmap_mode="r", allow_pickle=False)
        self.by_token = {str(token): row for row, token in enumerate(self.tokens)}
        if len(self.by_token) != len(self.tokens) or len(self.tokens) != sum(self.split_rows.values()):
            raise ValueError("Broken DA-WAM token index")
        self.arrays = {split: np.load(root / f"{split}.npy", mmap_mode="r", allow_pickle=False) for split in SPLITS}
        if any(array.shape != (self.split_rows[split], *SHAPE) or array.dtype != np.float16 for split, array in self.arrays.items()):
            raise ValueError("Broken DA-WAM array format")

    def targets_at(self, split, row, action_ids=None):
        if split not in self.split_rows or not 0 <= row < self.split_rows[split]:
            raise IndexError(f"Invalid DA-WAM row: {split} {row}")
        values = self.arrays[split][row]
        if action_ids is None:
            return values
        ids = np.asarray(action_ids)
        if ids.ndim != 1 or ids.dtype.kind not in "iu" or np.any(ids < 0) or np.any(ids >= SHAPE[0]):
            raise ValueError("Expected 1-D integer IDs in [0,8191]")
        return values[ids]

    def targets(self, token, action_ids=None):
        row = self.by_token[token]
        train_count = self.split_rows["TRAIN"]
        if row < train_count:
            return self.targets_at("TRAIN", row, action_ids)
        return self.targets_at("TUNE", row - train_count, action_ids)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--v2-index", type=Path, help="Optional check against DriveSuprim tokens.npy")
    pack(parser.parse_args())


if __name__ == "__main__":
    main()

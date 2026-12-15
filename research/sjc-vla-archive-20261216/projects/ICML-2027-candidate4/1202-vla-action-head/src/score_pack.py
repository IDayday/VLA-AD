"""Pack immutable DriveSuprim target shards into resumable memory-mapped blocks."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import errno
import fcntl
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import os
from time import monotonic, sleep
from uuid import uuid4

import numpy as np

from score_navsim import BINDING, COUNT, TASK
from score_training_labels import DRIVESUPRIM, DRIVESUPRIM_VOCAB_SHA256, METRICS


SCHEMA = 1
SPLITS = ("TRAIN", "TUNE")
ACTIONS = 8192
TRANSIENT_IO = {errno.ESTALE, errno.EIO, errno.EAGAIN, errno.ETIMEDOUT}


def retry(operation):
    for attempt in range(6):
        try:
            return operation()
        except OSError as error:
            if error.errno not in TRANSIENT_IO or attempt == 5:
                raise
            sleep(0.15 * 2**attempt)


def read(path):
    return retry(path.read_bytes)


def digest(path):
    def compute():
        with path.open("rb") as source:
            contents = sha256()
            while block := source.read(2**20):
                contents.update(block)
        return contents.hexdigest()

    return retry(compute)


def encode(value):
    return (json.dumps(value, allow_nan=False, sort_keys=True, separators=(",", ":")) + "\n").encode()


def atomic(path, callback):
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        def serialize():
            with temporary.open("wb") as sink:
                callback(sink)
        retry(serialize)
        retry(lambda: temporary.replace(path))
    finally:
        retry(lambda: temporary.unlink(missing_ok=True))


def write_bytes(path, contents):
    atomic(path, lambda sink: sink.write(contents))


def write_array(path, array):
    atomic(path, lambda sink: np.save(sink, array, allow_pickle=False))


def source_row(source, token):
    path = source / f"{token}.npz"
    content = read(path)
    with np.load(BytesIO(content), allow_pickle=False) as raw:
        if set(raw.files) != set(METRICS):
            raise ValueError(f"Unexpected label fields in {path}")
        values = [raw[field] for field in METRICS]
    if any(value.shape != (ACTIONS,) or value.dtype != np.float32 for value in values):
        raise ValueError(f"Unexpected shape or dtype in {path}")
    row = np.stack(values, axis=1)
    if not (np.isfinite(row).all() and np.all((0 <= row) & (row <= 1))):
        raise ValueError(f"Label outside [0,1] in {path}")
    packed = row.astype(np.float16)
    if not np.array_equal(row, packed):
        raise ValueError(f"Source contains values that are not exactly representable as float16: {path}")
    return packed, sha256(content).hexdigest()


def pack_block(source, output, protocol_sha, name, tokens):
    block_path = output / f"{name}.npy"
    receipt_path = output / f"{name}.json"
    identity = {"protocol_sha256": protocol_sha, "tokens": tokens}
    if receipt_path.exists():
        receipt = json.loads(read(receipt_path))
        if receipt["identity"] != identity or receipt["data_sha256"] != digest(block_path):
            raise ValueError(f"Existing block failed integrity checks: {block_path}")
    else:
        labels = np.empty((len(tokens), ACTIONS, len(METRICS)), dtype=np.float16)
        input_hashes = []
        for index, token in enumerate(tokens):
            labels[index], source_sha = source_row(source, token)
            input_hashes.append(source_sha)
        write_array(block_path, labels)
        receipt = {"identity": identity, "data_sha256": digest(block_path), "source_shards_sha256": input_hashes}
        write_bytes(receipt_path, encode(receipt))
    return {"rows": len(tokens), "data_sha256": receipt["data_sha256"],
            "source_shards_sha256": sha256(encode(receipt["source_shards_sha256"])).hexdigest()}


def pack(args):
    begin = monotonic()
    source = args.source.resolve()
    output = args.output.resolve()
    if not output.is_relative_to(TASK) or output == TASK:
        raise ValueError("Use an output directory within this task")
    shard_root = source / "static_scores_navtrain_sharded"
    release_data = read(shard_root / "_SUCCESS.json")
    release = json.loads(release_data)
    if (release["schema_version"], release["vocab_size"], release["num_tokens"], tuple(release["metrics"])) != (
        1, ACTIONS, sum(COUNT[split] for split in SPLITS), METRICS
    ):
        raise ValueError(f"Unexpected source release: {shard_root}")
    vocab_data = read(source / "test_8192_kmeans.npy")
    if sha256(vocab_data).hexdigest() != DRIVESUPRIM_VOCAB_SHA256:
        raise ValueError(f"Unexpected source vocabulary: {source}")
    binding_data = read(BINDING)
    binding = json.loads(binding_data)
    selected = {}
    for split in SPLITS:
        rows = binding[split]
        tokens = sorted({row["token"] for row in rows})
        if len(tokens) != COUNT[split] or len(rows) != len(tokens):
            raise ValueError(f"Unexpected membership in {split}")
        selected[split] = tokens[:args.limit_per_split]
    if len(set(selected["TRAIN"] + selected["TUNE"])) != sum(map(len, selected.values())):
        raise ValueError("TRAIN and TUNE overlap")

    protocol = {"schema": SCHEMA, "source": str(source), "vocabulary_sha256": DRIVESUPRIM_VOCAB_SHA256,
                "source_manifest_sha256": sha256(release_data).hexdigest(), "binding_sha256": sha256(binding_data).hexdigest(),
                "packer_sha256": digest(Path(__file__)), "metrics": list(METRICS), "shape_after_row_axis": [ACTIONS, len(METRICS)],
                "dtype": "float16", "split_rows": {split: len(tokens) for split, tokens in selected.items()},
                "block_size": args.block_size, "smoke": args.limit_per_split is not None}
    protocol_bytes = encode(protocol)
    protocol_sha = sha256(protocol_bytes).hexdigest()
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".pack.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        plan = output / "protocol.json"
        if plan.exists() and read(plan) != protocol_bytes:
            raise ValueError(f"Existing output uses another pack protocol: {output}")
        if not plan.exists():
            write_bytes(plan, protocol_bytes)
        done = output / "complete.json"
        if done.exists():
            reader = PackedDriveSuprim(output, allow_smoke=True)
            print(f"Pack already complete with {len(reader.tokens)} rows: {done}", flush=True)
            return
        index_path = output / "tokens.npy"
        write_array(index_path, np.asarray(selected["TRAIN"] + selected["TUNE"], dtype="U16"))
        write_bytes(output / "vocab_10hz.npy", vocab_data)
        blocks = output / "blocks"
        blocks.mkdir(exist_ok=True)
        receipts = {}
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            jobs = {}
            for split, tokens in selected.items():
                for start in range(0, len(tokens), args.block_size):
                    name = f"{split}.{start // args.block_size:06d}"
                    job = executor.submit(pack_block, shard_root / "train", blocks, protocol_sha, name,
                                          tokens[start:start + args.block_size])
                    jobs[job] = name
            for job in as_completed(jobs):
                receipts[jobs[job]] = job.result()
                if len(receipts) % 64 == 0 or len(receipts) == len(jobs):
                    print(f"Packed {len(receipts)}/{len(jobs)} blocks", flush=True)
        if sum(block["rows"] for block in receipts.values()) != sum(protocol["split_rows"].values()):
            raise ValueError("Packed row count disagrees with requested cohorts")
        receipt = {"protocol_sha256": protocol_sha, "tokens_sha256": digest(index_path),
                   "blocks": receipts, "elapsed_s": monotonic() - begin}
        write_bytes(done, encode(receipt))
        print(f"Saved {sum(protocol['split_rows'].values())} rows in {receipt['elapsed_s']:.1f}s: {done}", flush=True)


class PackedDriveSuprim:
    """Read exactly represented DriveSuprim components by token or split-local row."""

    metric_names = METRICS

    def __init__(self, path, allow_smoke=False):
        self.root = Path(path)
        done = self.root / "complete.json"
        if not done.is_file():
            raise ValueError(f"Packed labels are not ready: {done}")
        receipt = json.loads(read(done))
        raw_protocol = read(self.root / "protocol.json")
        if receipt["protocol_sha256"] != sha256(raw_protocol).hexdigest():
            raise ValueError("Label pack protocol hash mismatch")
        self.protocol = json.loads(raw_protocol)
        if (self.protocol["schema"], self.protocol["dtype"], tuple(self.protocol["metrics"])) != (SCHEMA, "float16", METRICS):
            raise ValueError("Unexpected label pack format")
        if self.protocol["smoke"] and not allow_smoke:
            raise ValueError("This label pack is a smoke subset")
        self.split_rows = self.protocol["split_rows"]
        if not self.protocol["smoke"] and self.split_rows != {split: COUNT[split] for split in SPLITS}:
            raise ValueError("Unexpected packed split size")
        if sum(val["rows"] for val in receipt["blocks"].values()) != sum(self.split_rows.values()):
            raise ValueError("Incomplete block coverage")
        token_path = self.root / "tokens.npy"
        vocab_path = self.root / "vocab_10hz.npy"
        if digest(token_path) != receipt["tokens_sha256"] or digest(vocab_path) != DRIVESUPRIM_VOCAB_SHA256:
            raise ValueError("Packed index or vocabulary hash mismatch")
        self.tokens = np.load(token_path, mmap_mode="r", allow_pickle=False)
        if self.tokens.shape != (sum(self.split_rows.values()),):
            raise ValueError("Broken packed token index")
        self.poses_10hz = np.load(vocab_path, mmap_mode="r", allow_pickle=False)
        self.poses_2hz = self.poses_10hz[:, 4::5]
        self.by_token = {str(token): row for row, token in enumerate(self.tokens)}
        if len(self.by_token) != len(self.tokens):
            raise ValueError("Packed token index contains duplicates")
        self.block_size = self.protocol["block_size"]
        self.block_receipts = receipt["blocks"]

    @lru_cache(maxsize=32)
    def _block(self, split, index):
        name = f"{split}.{index:06d}"
        metadata = self.block_receipts[name]
        path = self.root / "blocks" / f"{name}.npy"
        data = retry(lambda: np.load(path, mmap_mode="r", allow_pickle=False))
        if data.shape != (metadata["rows"], ACTIONS, len(METRICS)) or data.dtype != np.float16:
            raise ValueError(f"Broken packed block: {path}")
        return data

    def targets_at(self, split, row, action_ids=None):
        """Read [actions, metrics] for an index within TRAIN or TUNE."""
        if split not in self.split_rows or not 0 <= row < self.split_rows[split]:
            raise IndexError(f"Invalid packed row: {split} {row}")
        block, offset = divmod(row, self.block_size)
        values = self._block(split, block)[offset]
        if action_ids is None:
            return values
        ids = np.asarray(action_ids)
        if ids.ndim != 1 or ids.dtype.kind not in "iu" or np.any(ids < 0) or np.any(ids >= ACTIONS):
            raise ValueError(f"Expected 1-D integer action IDs between 0 and {ACTIONS-1}")
        return values[ids]

    def targets(self, token, action_ids=None):
        """Read [actions, metrics] for a scene token in the frozen TRAIN/TUNE index."""
        row = self.by_token[token]
        train_count = self.split_rows["TRAIN"]
        if row < train_count:
            return self.targets_at("TRAIN", row, action_ids)
        return self.targets_at("TUNE", row - train_count, action_ids)


def label_proxy(targets):
    """DriveSuprim component proxy without adjacent extended comfort, in [0, 1]."""
    nc, dac, ttc, ep, ddc, lk, tlc, hc = np.moveaxis(np.asarray(targets, dtype=np.float32), -1, 0)
    return nc * dac * ddc * tlc * (5 * ep + 5 * ttc + 2 * lk + 2 * hc) / 14


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source", type=Path, default=DRIVESUPRIM)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--block-size", type=int, default=128)
    parser.add_argument("--limit-per-split", type=int, help="Produce a smoke-only pack with this many scenes per split")
    args = parser.parse_args()
    if not 1 <= args.workers <= len(os.sched_getaffinity(0)):
        parser.error("Workers must fit the assigned CPU allocation")
    if args.block_size < 1 or (args.limit_per_split is not None and args.limit_per_split < 1):
        parser.error("Block size and smoke size must be positive")
    pack(args)


if __name__ == "__main__":
    main()

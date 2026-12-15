"""Read full Edge observations directly from immutable, atomically committed chunks."""

from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from source import FEATURE_ROOT, SOURCE, TRAIN, load, plan_root, read, sha


class MappedFeatures:
    def __init__(self, root, chunks, coordinates, tokens, indices, plan_sha):
        self.root = Path(root)
        self.chunks = chunks
        self.coordinates = coordinates
        self.tokens = tokens
        self.indices = indices
        self.plan_sha = plan_sha
        if coordinates.shape != (len(tokens), 2) or len(indices) != len(tokens):
            raise ValueError("Feature coordinates, tokens and global indices must align")

    @lru_cache(maxsize=1024)
    def block(self, number):
        block = self.chunks[number]
        folder = self.root / block["name"]
        receipt = read(folder / "complete.json")
        if (receipt["count"], receipt["plan_sha256"], receipt["rows_sha256"]) != (
                block["count"], self.plan_sha, block["sha256"]):
            raise ValueError(f"Edge output receipt does not match source chunk {folder}")
        z, query, index, token = [load(folder / f"{key}.npy") for key in ("z", "query", "index", "token")]
        if (z.shape != (block["count"], 132, 2048) or z.dtype != np.uint16
                or query.shape != (block["count"], 2048) or query.dtype != np.uint16
                or index.dtype != np.int64 or token.dtype.kind not in "SU"):
            raise ValueError(f"Unexpected Edge BF16 block layout {folder}")
        return z, query, index, token

    def selection(self, rows, block_no):
        coordinates = self.coordinates[rows]
        source_rows = coordinates[:, 1]
        z, q, index, token = self.block(int(block_no))
        if (not np.array_equal(index[source_rows], self.indices[rows])
                or not np.array_equal(token[source_rows].astype(str), self.tokens[rows])):
            raise ValueError(f"Feature row identity disagrees in {self.root} block {block_no}")
        return z[source_rows], q[source_rows]

    def gather(self, rows):
        rows = np.asarray(rows, dtype=np.int64)
        features = np.empty((len(rows), 132, 2048), np.uint16)
        query = np.empty((len(rows), 2048), np.uint16)
        blocks = self.coordinates[rows, 0]
        for block in np.unique(blocks):
            positions = np.flatnonzero(blocks == block)
            features[positions], query[positions] = self.selection(rows[positions], block)
        return {"z": torch.from_numpy(features).view(torch.bfloat16),
                "query": torch.from_numpy(query).view(torch.bfloat16)}

    def resident(self, device):
        device = torch.device(device)
        if device.type != "cuda":
            raise ValueError("The full FIT resident cache requires an authorized PPU")
        free_bytes, _ = torch.cuda.mem_get_info(device)
        needed = len(self.indices) * (132 * 2048 + 2048) * 2
        if free_bytes < needed + 8 * 2**30:
            raise ValueError(f"Insufficient accelerator memory for the registered FIT cache: {free_bytes} available")
        z = torch.empty((len(self.indices), 132, 2048), dtype=torch.bfloat16, device=device)
        q = torch.empty((len(self.indices), 2048), dtype=torch.bfloat16, device=device)
        permutation = np.empty(len(self.indices), np.int64)
        blocks = self.coordinates[:, 0]
        start = 0
        for block in np.unique(blocks):
            rows = np.flatnonzero(blocks == block)
            spatial, query = self.selection(rows, block)
            end = start + len(rows)
            z[start:end].copy_(torch.from_numpy(spatial).view(torch.bfloat16))
            q[start:end].copy_(torch.from_numpy(query).view(torch.bfloat16))
            permutation[rows] = np.arange(start, end)
            start = end
        torch.cuda.synchronize(device)
        return {"z": z, "query": q, "storage_order": torch.from_numpy(permutation).to(device),
                "feature_bytes": needed}


def verified_npy(root, proof, key):
    file = root / key
    if sha(file) != proof["files_sha256"][key]:
        raise ValueError(f"Source binding changed: {file}")
    return load(file)


def bound_train(bone, role, confirmation=None):
    source = read(SOURCE / "complete.json")
    if source["status"] != "FULL_TRAIN_IDENTITY_AND_A_TARGETS_BOUND":
        raise ValueError("A supervision has not been audited")
    if role == "confirm" and (
            not confirmation or read(confirmation).get("status") != "FULL_DESIGN_FROZEN_FOR_CONFIRMATION"):
        raise ValueError("CONFIRM observations require the frozen DESIGN nomination")
    evidence = source["plans"][bone]
    plan_file = plan_root(bone) / "plan.json"
    if evidence["sha256"] != sha(plan_file):
        raise ValueError("Prior TRAIN chunk plan changed")
    root = FEATURE_ROOT / f"{bone}-formal"
    ready_file = root / "train-ready.json"
    ready = read(ready_file)
    if (ready["status"] != "accepted" or ready["split"] != "TRAIN" or ready["count"] != 85813
            or ready["plan_sha256"] != evidence["sha256"]):
        raise ValueError(f"Full causal TRAIN has not been accepted for {bone}")
    rows = verified_npy(SOURCE, source, f"{role}-rows.npy")
    index = verified_npy(SOURCE, source, "index.npy")[rows]
    tokens = verified_npy(SOURCE, source, "token.npy")[rows]
    coordinates = verified_npy(SOURCE, source, f"{bone}-rows.npy")[rows]
    mapped = MappedFeatures(root / "TRAIN", evidence["chunks"], coordinates, tokens, index, evidence["sha256"])
    return mapped, rows, source, sha(ready_file)


def past_state(rows):
    return np.array(load(TRAIN / "aux.npy")[rows], dtype=np.float32, copy=True)

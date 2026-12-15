"""Read fixed or scene-conditioned NAVTRAIN action labels without writing to the banks."""

import hashlib
import importlib.util
import json
from pathlib import Path
import re
import sys

import numpy as np


SUPRIM = Path("/mnt/zhangt_workspace/ddp_drs_assets/drivesuprim")
SUPRIM_VOCAB_SHA256 = "cc44a31e75a53406db59f026f0358de97931e726f10254542f98d2a87a38ad35"
SUPRIM_METRICS = (
    "no_at_fault_collisions", "drivable_area_compliance", "time_to_collision_within_bound",
    "ego_progress", "driving_direction_compliance", "lane_keeping", "traffic_light_compliance",
    "history_comfort",
)
REGISTER_SOURCE = Path("/mnt/zhangt_workspace/project/VLA-Drive-DDP-DRS")
REGISTER = REGISTER_SOURCE / (
    "navsim_exp/register64_complete_pipeline/register64-r64d-off-formal-v2/candidate_bank"
)
LMDB_DEPENDENCIES = Path(__file__).resolve().parents[2] / "cache/native/deps"
TOKEN = re.compile(r"[0-9a-f]{16}\Z")


class StaticBank:
    """Eight donor metric arrays, with the original vocabulary index as action identity."""

    def __init__(self, source=SUPRIM, allowed_tokens=None):
        source = Path(source)
        self.root = source / "static_scores_navtrain_sharded"
        manifest = json.loads((self.root / "_SUCCESS.json").read_text())
        if (manifest["split"], manifest["vocab_size"], tuple(manifest["metrics"])) != (
            "train", 8192, SUPRIM_METRICS
        ):
            raise ValueError(f"Unexpected DriveSuprim bank schema at {self.root}")
        path = source / "test_8192_kmeans.npy"
        if hashlib.sha256(path.read_bytes()).hexdigest() != SUPRIM_VOCAB_SHA256:
            raise ValueError(f"Vocabulary does not match the released candidate index at {path}")
        self.vocabulary = np.load(path, mmap_mode="r", allow_pickle=False)
        if self.vocabulary.shape != (8192, 40, 3) or not np.isfinite(self.vocabulary).all():
            raise ValueError(f"Invalid DriveSuprim vocabulary at {path}")
        self.allowed_tokens = None if allowed_tokens is None else frozenset(allowed_tokens)

    def get(self, token, candidate_ids=None, interval=0.1):
        if not isinstance(token, str) or not TOKEN.fullmatch(token):
            raise ValueError(f"Invalid NAVSIM token {token!r}")
        if self.allowed_tokens is not None and token not in self.allowed_tokens:
            raise KeyError(f"Token {token} is outside the caller's training partition")
        ids = np.arange(len(self.vocabulary)) if candidate_ids is None else np.asarray(candidate_ids)
        if ids.ndim != 1 or not ids.size or ids.dtype.kind not in "iu" or (ids < 0).any() or (ids >= 8192).any():
            raise ValueError("candidate_ids must be a nonempty 1D integer array indexing the released vocabulary")
        if interval not in (0.1, 0.5):
            raise ValueError("Supported intervals are 0.1 and 0.5 seconds")
        with np.load(self.root / "train" / f"{token}.npz", allow_pickle=False) as source:
            if set(source.files) != set(SUPRIM_METRICS):
                raise ValueError(f"Unexpected metric columns for {token}")
            metrics = []
            for name in SUPRIM_METRICS:
                values = source[name]
                if values.shape != (8192,):
                    raise ValueError(f"Unexpected metric shape for {token}/{name}")
                metrics.append(values[ids])
        metrics = np.stack(metrics, axis=-1).astype(np.float32, copy=False)
        if not np.isfinite(metrics).all() or (metrics < 0).any() or (metrics > 1).any():
            raise ValueError(f"Invalid metric values for {token}")
        poses = self.vocabulary[ids]
        if interval == 0.5:
            poses = poses[:, 4::5]
        return {"token": token, "candidate_ids": ids, "poses": poses, "metrics": metrics,
                "metric_names": SUPRIM_METRICS, "interval": interval}


def register_reader(split, source=REGISTER, allowed_tokens=None):
    """Return the source LMDB reader and a restricted NumPy action-label accessor."""
    if split not in ("train", "val"):
        raise ValueError("Register64 is available on the two historical NAVTRAIN partitions")
    sys.dont_write_bytecode = True
    if importlib.util.find_spec("lmdb") is None and (LMDB_DEPENDENCIES / "lmdb").is_dir():
        sys.path.append(str(LMDB_DEPENDENCIES))
    if str(REGISTER_SOURCE) not in sys.path:
        sys.path.insert(0, str(REGISTER_SOURCE))
    from starVLA.candidate_bank import CandidateBankReader

    reader = CandidateBankReader(Path(source) / split, strict=True)
    if reader.manifest.split != split:
        raise ValueError("Register64 partition differs from its manifest")
    allowed = None if allowed_tokens is None else frozenset(allowed_tokens)

    def get(token):
        if allowed is not None and token not in allowed:
            raise KeyError(f"Token {token} is outside the caller's training partition")
        row = reader.get(token)
        poses = row["proposals"].float().numpy()
        fields = tuple(reader.manifest.metric_schema)
        labels = np.stack([row["metrics"][name].float().numpy() for name in fields], axis=-1)
        return {"token": token, "candidate_ids": np.arange(len(poses)), "poses": poses, "metrics": labels,
                "metric_names": fields, "interval": 0.5}

    return reader, get

"""Read DriveSuprim's published fixed-vocabulary targets from local shards."""

import json
from pathlib import Path

import numpy as np

from score_navsim import BINDING, digest, load_cohort


DRIVESUPRIM = Path("/mnt/zhangt_workspace/ddp_drs_assets/drivesuprim")
DRIVESUPRIM_VOCAB_SHA256 = "cc44a31e75a53406db59f026f0358de97931e726f10254542f98d2a87a38ad35"
METRICS = (
    "no_at_fault_collisions", "drivable_area_compliance", "time_to_collision_within_bound",
    "ego_progress", "driving_direction_compliance", "lane_keeping", "traffic_light_compliance", "history_comfort",
)


class DriveSuprimLabels:
    """External NAVSIM v2 components keyed by scene token and original vocabulary index.

    Use poses_10hz to look up the exact supervised command. poses_2hz contains
    the sampled waypoints of that command for deployment at 0.5 s cadence.
    """

    metric_names = METRICS

    def __init__(self, split="TRAIN", root=DRIVESUPRIM):
        if split not in {"TRAIN", "TUNE"}:
            raise ValueError("DriveSuprim training labels cover TRAIN and TUNE")
        root = Path(root)
        vocab = root / "test_8192_kmeans.npy"
        if digest(vocab) != DRIVESUPRIM_VOCAB_SHA256:
            raise ValueError(f"Unexpected DriveSuprim vocabulary: {vocab}")
        self.poses_10hz = np.load(vocab, mmap_mode="r", allow_pickle=False)
        if self.poses_10hz.shape != (8192, 40, 3) or self.poses_10hz.dtype != np.float32:
            raise ValueError("Unexpected DriveSuprim vocabulary dimensions or type")
        self.poses_2hz = self.poses_10hz[:, 4::5]
        labels = root / "static_scores_navtrain_sharded"
        metadata = json.loads((labels / "_SUCCESS.json").read_bytes())
        if (metadata["schema_version"], metadata["num_tokens"], metadata["vocab_size"], tuple(metadata["metrics"])) != (
            1, 103288, 8192, self.metric_names
        ):
            raise ValueError(f"Unexpected DriveSuprim label release: {labels}")
        self.label_dir = labels / "train"
        self.split = split
        self.tokens = frozenset(load_cohort(BINDING.read_bytes(), split))

    def targets(self, token, action_ids=None):
        """Return float32 [n_actions, n_metrics] for original integer IDs."""
        if token not in self.tokens:
            raise KeyError(f"{token} is outside the requested {self.split} cohort")
        ids = slice(None)
        if action_ids is not None:
            ids = np.asarray(action_ids)
            if ids.ndim != 1 or ids.dtype.kind not in "iu" or np.any(ids < 0) or np.any(ids >= 8192):
                raise ValueError("Action IDs must be a 1-D array of integers in [0,8191]")
        path = self.label_dir / f"{token}.npz"
        with np.load(path, allow_pickle=False) as shard:
            if set(shard.files) != set(self.metric_names):
                raise ValueError(f"Unexpected labels in {path}")
            values = [shard[field] for field in self.metric_names]
        if any(value.shape != (8192,) or value.dtype != np.float32 for value in values):
            raise ValueError(f"Unexpected shape or type in {path}")
        result = np.stack([value[ids] for value in values], axis=1)
        if not (np.isfinite(result).all() and np.all((0 <= result) & (result <= 1))):
            raise ValueError(f"DriveSuprim label outside [0,1] in {path}")
        return result

"""Paths and frozen protocol identifiers for the first campaign's HUGSIM stage."""

import hashlib
import json
import os
from pathlib import Path
from uuid import uuid4


TASK = Path(__file__).resolve().parents[2]
PROJECT = TASK.parent
WORK = TASK / "work/hugsim"
RUNTIME = WORK / "runtime"
DATA = Path("/mnt/data/hugsim")
PRIOR = PROJECT.parent / "ReCogDrive/1104-hugsim_core_workflow_evaluation"
VENDOR = PRIOR / "vendor"
SOURCE = VENDOR / "HUGSIM-62c690d39fd90020e68a196bd8bcc1c4d4191f2e"
FROZEN = PRIOR / "frozen_code/r006"
DRIVER_ENV = PROJECT / "public/envs/alpamayo-drivers-ppu22"
SITE = PROJECT / "public/envs/nurec-ppu-sdk22/lib/python3.12/site-packages"
BASE_MODELS = ("edge", "1.5")
MODELS = (*BASE_MODELS, "edge-single")
WEIGHT_MODEL = {"edge": "edge", "1.5": "1.5", "edge-single": "edge"}
CANDIDATE_COUNT = {"edge": 6, "1.5": 1, "edge-single": 1}
CONTROLLERS = ("strict_upstream", "corrected_heading_v1")
SEEDS = (20261121, 20261122, 20261123)
CAMERAS = {
    "camera_cross_left_120fov": "CAM_FRONT_LEFT",
    "camera_front_wide_120fov": "CAM_FRONT",
    "camera_cross_right_120fov": "CAM_FRONT_RIGHT",
    "camera_rear_left_70fov": "CAM_BACK_LEFT",
    "camera_rear_right_70fov": "CAM_BACK_RIGHT",
    "camera_front_tele_30fov": "FRONT_TELE",
}
CAMERAS_BY_MODEL = {
    "edge": tuple(CAMERAS),
    "edge-single": tuple(CAMERAS),
    "1.5": tuple(key for key in CAMERAS if "rear" not in key),
}


def digest(path):
    with Path(path).open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(f".{uuid4().hex}.tmp")
    try:
        temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def seed(key):
    return int.from_bytes(hashlib.sha256(key.encode()).digest()[:4], "big")

"""Paths and immutable receipt helpers for the Waymo validation campaign."""

import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

HERE = Path(__file__).resolve().parent
TASK = HERE.parents[1]
OUT = TASK / "runtime/edge-waymo"
ALPA = TASK.parents[1] / "Alpamayo"
TEAM = ALPA / "1127-wod-e2e-adaptation"
BATCH = ALPA / "1127-batch4-edge-navsim-posttraining"
DATA = Path("/mnt/data/waymo_open_dataset_end_to_end_camera_v_1_0_0")
CACHE = TEAM / "work/dsw-baseline-20261122/validation"
REVIEW = TASK / "research/edge-waymo-protocol.md"
FREEZE = OUT / "freeze.json"
RUNTIME = OUT / "observations"
MOTION_ARMS = ("original", "native-soft-mix", "teacher-native-soft-mix", "six-components")
ARMS = (*MOTION_ARMS, "expert")
SEED = 20261122
FRONT = (-2_000_000, -1_000_000, -500_000, -100_000, 0)
SIDE = (-1_000_000, -100_000, 0)
JOB = "dlch36bkb1sl1c3u"


def read(path):
    return json.loads(Path(path).read_bytes())


def sha(path):
    with Path(path).open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def bind(path):
    return {"path": str(path), "sha256": sha(path)}


def write(path, doc):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write((json.dumps(doc, indent=2, sort_keys=True, allow_nan=False) + "\n").encode())
            stream.flush()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def once(path, doc):
    if path.exists():
        if read(path) != doc:
            raise ValueError(f"Frozen receipt changed: {path}")
    else:
        write(path, doc)

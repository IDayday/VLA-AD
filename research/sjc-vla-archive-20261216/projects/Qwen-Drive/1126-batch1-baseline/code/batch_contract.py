"""Frozen identities and atomic publication shared by the baseline workers."""

from contextlib import contextmanager
import fcntl
import hashlib
import json
from pathlib import Path
from uuid import uuid4

TASK = Path(__file__).resolve().parents[1]
PROJECT = TASK.parent
INTEGRATION = PROJECT / "1125-qwen_drive_integration"
ALPAMAYO = PROJECT.parent / "Alpamayo"
BASELINE = ALPAMAYO / "1121-first-baselines"
NAV_ROOT = PROJECT.parent / "ReCogDrive/1102-navsim_v2_epdms_evaluation"
MANIFEST = NAV_ROOT / "resources/DATA.json"
NAVHARD = NAV_ROOT / "resources/NAVHARD_CASES.json"
HUG_POPULATION = BASELINE / "work/hugsim/population.json"
ALPA_POPULATION = ALPAMAYO / "public/manifests/nurec-26.01-eval875.csv"
WEIGHTS = PROJECT / "weights/Qwen-Drive-1.0-4B"
RESOURCES = TASK / "resources"
COUNTS = {"TRAIN": 85813, "TUNE": 17475, "TEST": 12146, "NAVHARD": 5912}
HEADS = ("il", "rl")
SEEDS = (20261121, 20261122, 20261123)
MAIN_SEED = 20261122
VLM = "b9de4bf448f57485fdaa45c60b1eea8e41a4b6ae82ec0cee8855a1e0301caccc"


def read(path):
    return json.loads(Path(path).read_bytes())


def encode(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


@contextmanager
def atomic(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        yield tmp
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def write(path, value):
    with atomic(path) as tmp:
        tmp.write_bytes(encode(value) + b"\n")


@contextmanager
def exclusive(path, *, wait=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX if wait else fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield

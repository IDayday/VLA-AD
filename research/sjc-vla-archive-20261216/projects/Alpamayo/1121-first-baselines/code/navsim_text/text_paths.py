"""Task locations and immutable NAVSIM text replay contract."""

from pathlib import Path
import sys


TASK = Path(__file__).resolve().parents[2]
PROJECT = TASK.parent
SOURCE = PROJECT / "1121-first-baselines"
WORK = TASK / "work/navsim-text"
BASELINE = SOURCE / "work/navsim"
SEED = 20261122
MODEL = "edge-single"
NODES = ("dlczj2mff063pi2o", "dlc15cu3grkqd5xb")
COUNTS = {"TRAIN": 17091, "TUNE": 3540}
GROUP = "alpa1125-navsim-text"

sys.path.insert(0, str(SOURCE / "code/navsim_r2"))
from contract import read, retry, write


def freeze(path, payload):
    if path.exists():
        if read(path) != payload:
            raise ValueError(f"Existing task plan differs: {path}")
    else:
        write(path, payload)

"""Pinned inputs for the causal extended-comfort evaluation."""

from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
BATCH4 = ROOT.parent / "1127-batch4-edge-navsim-posttraining"
SCORER = ROOT.parent / "1121-first-baselines/code/navsim_r2"
FACILITY = ROOT.parent.parent / "compute-pool"
sys.path[:0] = [str(SCORER), str(FACILITY)]
from poollib.common import atomic, read
from poollib.monitor import progress


SEED = 20261122
GROUPS = ("g5", "g2v2")
COVERAGE = 12146
EGO_MANIFEST = ROOT / "work/inertial/ego.pkl"
EGO_ACCEPTANCE = ROOT / "records/inertial-ego-manifest.json"


def report_progress(done, total, phase):
    import os
    if os.environ.get("COMPUTE_POOL_RUN_DIR"):
        progress(done, total, phase)

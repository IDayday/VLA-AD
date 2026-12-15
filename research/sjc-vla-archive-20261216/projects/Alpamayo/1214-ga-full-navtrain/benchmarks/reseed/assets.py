"""Resolve the frozen assets with this process's evaluation seed."""
import os
from pathlib import Path
from runpy import run_path

source = Path(__file__).resolve().parents[2] / "code" / "assets.py"
globals().update({key: value for key, value in run_path(str(source)).items() if not key.startswith("__")})
EVAL_SEED = int(os.environ["EDGE_BENCHMARK_EVAL_SEED"])
if EVAL_SEED not in (20261123, 20261126):
    raise ValueError("Expected one of the two supplemental benchmark seeds")

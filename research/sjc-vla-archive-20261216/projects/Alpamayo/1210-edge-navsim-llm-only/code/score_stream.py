"""Isolate the original scorer's writable caches in this task."""

import importlib.util
import os
from pathlib import Path
import sys


task = Path(__file__).resolve().parents[1]
path = Path(os.environ["BATCH4"]) / "selection/code/score_stream.py"
spec = importlib.util.spec_from_file_location("batch4_score_stream", path)
scorer = importlib.util.module_from_spec(spec)
# The process pool pickles its initializer and block function by module name.
sys.modules[spec.name] = scorer
spec.loader.exec_module(scorer)
scorer.SEL = task / "work/evaluation"
if __name__ == "__main__":
    scorer.main()

"""Run the fourth-batch predictor with a task-local, raw-view image cache."""

import hashlib
import importlib.util
import os
from pathlib import Path

import visuals


task = Path(__file__).resolve().parents[1]
batch4 = Path(os.environ["BATCH4"])
original_identity = visuals.identity()
generation_path = batch4 / "selection/code/generation.py"
cache = task / "work/evaluation/frames"
visuals.directory = lambda log: cache / log
visuals.VIEWS = tuple((camera, wide) for camera, wide in visuals.VIEWS if not wide)
identity = hashlib.sha256(original_identity.encode() + Path(__file__).read_bytes()).hexdigest()
visuals.identity = lambda: identity
spec = importlib.util.spec_from_file_location("batch4_generation", generation_path)
generation = importlib.util.module_from_spec(spec)
spec.loader.exec_module(generation)
generation.main()

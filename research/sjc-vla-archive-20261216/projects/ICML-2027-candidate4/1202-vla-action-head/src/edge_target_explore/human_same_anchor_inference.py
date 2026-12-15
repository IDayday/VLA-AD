"""Path-loadable exact shared-human A policy used by external simulators."""

from pathlib import Path
import sys

source=str(Path(__file__).resolve().parent)
if source not in sys.path:
    sys.path.insert(0,source)

from human_same_anchor_actor import load_policy

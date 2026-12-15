"""Expose the verified four-command policy through a frozen path-loaded inference entry."""

from pathlib import Path
import sys

directory=str(Path(__file__).resolve().parent)
if directory not in sys.path:
    sys.path.insert(0,directory)

from offset_recovery_fourth_actor import load_policy

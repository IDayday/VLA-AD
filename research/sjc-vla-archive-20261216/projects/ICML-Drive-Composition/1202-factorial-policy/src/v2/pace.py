"""Evaluate four remaining corners of the geometry, range, and pace experiment."""
import importlib.util
import sys
from pathlib import Path

source = Path(__file__).with_name("score.py")
spec = importlib.util.spec_from_file_location("composition_v2", source)
runner = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = runner
spec.loader.exec_module(runner)
# Include the IL diagonal as a numerical control independent of the six-cell run.
runner.CELLS = ("aa", "aba", "aab", "bab", "bba")

if __name__ == "__main__":
    runner.main()
